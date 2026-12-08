# MCP 语音输出

MCP 服务只暴露一个工具，职责单一：把 LLM 生成的文本读出来。

| 工具 | 作用 |
| --- | --- |
| `tts_speak(text, tone='')` | 合成并播放；切分、排队、流式播放、打断全部由服务内部处理 |

LLM 只需要传「要说的文字」和可选的「语气」：

- 不需要传 `wait` / `stop` / `voice`；
- 不需要自己按标点切句，切分策略由语音助手决定；
- 一次调用可以传整段话，内部会自动切成小段并连续播放。

`tone` 是语气预留位，目前可留空；后续可映射到各 TTS 后端的情绪/风格参数。

## 内部怎么处理

`tts_speak` 复用主流程同一套 `build_synthesizer` + `StreamingSpeaker`：

- **原生流式后端**（如 CosyVoiceLocal）：边合成边播，首块音频延迟最低；
- **整段合成后端**（Qwen3 / CosyVoice HTTP、Edge）：按标点切成约 15 字的段，
  多个 worker 并行合成；播放第 N 段时，第 N+1 段已经准备好，段间不空等；
- 后端失败自动回退（熔断器避免每段都吃超时）；
- 内部阻塞到本轮播完再返回，主流程随后才继续收音，避免边播边录产生回声。

打断能力保留在 `TtsService.stop()`，由应用侧按需调用（例如打断词检测、
关闭服务），不暴露给 LLM。

## 合成走哪条路

MCP 进程按配置/硬件选择与主流程相同的 TTS 后端：

- Qwen3、CosyVoice HTTP：直接调用本地 HTTP worker，和 `vas auto` 共用模型，
  不重复占显存；
- Edge TTS：本地/云端 CLI 兜底；
- 不需要再通过 WebUI 的 `/api/tts/synthesize` 代理。

## 启动方式 A：stdio（OpenCode 自己拉起）

```jsonc
{
  "mcp": {
    "voice-assistant": {
      "type": "local",
      "command": [
        "/home/<你的用户名>/ling/.venv/bin/python",
        "-m", "vas.mcp_server"
      ],
      "enabled": true,
      // tts_speak 会阻塞到整段话播完，默认 5 秒不够
      "timeout": 600000
    }
  }
}
```

## 启动方式 B：HTTP（常驻服务）

```bash
# 手动前台运行
vas mcp --http --port 8383

# 或 systemd
./scripts/install-systemd.sh
systemctl --user enable --now vas-mcp.service
```

MCP 地址：

```text
http://127.0.0.1:8383/mcp
```

## 和自动模式的关系

`vas auto` 负责「听 → 想 → 说」的完整闭环，包含麦克风、ASR、唤醒和打断；
MCP 只负责「说」。两者可以同时运行：MCP 不会打开麦克风，TTS 后端通过
HTTP worker 共享。

默认情况下 `vas auto` 会把 LLM 的文字回复全部朗读出来。如果希望由 LLM
自己决定哪些内容值得读，在 `~/.config/vas/vas.env` 里设置：

```bash
VAS_SPEAK_VIA_MCP=1
```

开启后：

- `vas auto` 不再自动朗读文字回复，只把回复记录到日志和 WebUI；
- 提示词会告诉 LLM：需要让用户听到时，调用 `tts_speak`，只传要朗读的正文；
- 代码、路径、日志、长列表这些不需要读的内容留在文字里。

修改后重启 `vas.service` 生效。

## 使用示例

```text
tts_speak("今天北京晴，18 到 26 度。")
tts_speak("我没事，别担心。", tone="温柔")
```

音色不在这里指定，使用 WebUI 里设置的默认音色。
