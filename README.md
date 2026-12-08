# 灵 (Ling) · Voice Assistant

> ⚠️ **LLM 后端目前只适配 [OpenCode](https://github.com/sst/opencode)**（通过其 CLI 会话）。
> 对话、打断后追问等功能都依赖 OpenCode，其他 LLM 后端（OpenAI、本地模型等）尚未接入。
> 需要先安装并登录 OpenCode 才能完整使用。

语音对话助手：麦克风 → VAD → ASR → LLM → 流式 TTS → 播放器。
定位是「用语音和 AI 自然对话」，同时保留 Web 控制台和 MCP 能力。

- 唤醒词：**小灵 / 灵犀 / 灵儿**；打断词：小灵 / 灵儿 / 停下
- Web 控制台中英双语，可离线运行；模型清单见 `docs/MODELS.md`
- 改动历史见 `docs/CHANGELOG.md`

第一阶段改造已完成：

- **异步播报管道**：LLM 读取、TTS 合成、播放三段并行，慢后端不再阻塞下一段文本；
- **启动预加载**：TTS/ASR/唤醒/打断模型在启动时一次加载，后续不卸载；
- **双卡并行 TTS**：多个 Qwen3 worker 按段轮询，管道用 2 个合成线程并发、按段号保序播放；
- **服务熔断**：TTS/ASR 后端失败后短路一段时间，避免每段都等一次超时；
- **硬件自动适配**：探测 CPU/内存/GPU，自动决定 ASR 设备、分段长度、预取深度；
- **规范部署**：独立 venv、systemd user units、单实例锁、轮转日志、配置持久化；
- **管理页面**：对话记录、延迟指标、模型预加载状态、音色管理、在线配置。

## 架构

策略模式 + 适配器模式，各层解耦：

```
vas/
├── config.py          # 配置加载（环境变量 → dataclass → 硬件调参 → 文件覆盖）
├── config_store.py    # ~/.config/vas/config.json 持久化
├── hardware.py        # CPU/内存/GPU 探测 + 自动调参
├── bootstrap.py       # 组件组装 + 启动预加载
├── runtime.py         # 单实例锁、日志轮转、预加载执行器
├── state.py           # 对话记录、延迟指标、模型/服务状态
├── resilience.py      # 熔断器
├── segment.py         # 文本切分与语音清理
├── pipeline.py        # 异步流式播报（文本队列 → 合成线程 → 播放线程）
├── tts/               # TTS 层
│   ├── base.py        #   Synthesizer + FallbackSynthesizer（带熔断）
│   ├── factory.py     #   按配置/硬件组装后端链
│   ├── qwen3.py       #   Qwen3-TTS HTTP
│   ├── qwen3_pool.py  #   多卡 Qwen3 worker 轮询池
│   ├── cosyvoice.py   #   CosyVoice HTTP / 进程内流式
│   └── edge.py        #   edge-tts（MP3 自动转 WAV）
├── asr/               # ASR 层
│   ├── base.py        #   Transcriber + FallbackTranscriber（带熔断）
│   ├── sensevoice.py  #   SenseVoice（CPU/CUDA）
│   └── whisper.py     #   Whisper 回退
├── audio/             # 麦克风、VAD、播放器
├── wake/              # sherpa-onnx KWS 唤醒/打断
├── llm/               # OpenCode CLI 适配器
├── mcp_server.py      # MCP：只暴露 tts_speak（LLM 主动语音输出）
├── webui.py           # 管理控制台
└── cli.py             # vas health / doctor / say / bench-tts / auto
```

## 核心设计

**异步流水线**：`push()` 只切段入队，合成线程消费文本段、播放线程消费音频块。
队列满时才反压，慢 TTS 不会卡住 LLM 读取。

**启动预加载**：`bootstrap.preload_all()` 依次加载 TTS、ASR、唤醒 KWS、打断 KWS、
LLM 会话，并把结果写入 `RuntimeState`，WebUI 的「系统」页可直接看到。

**熔断 + 回退**：每个 TTS/ASR 后端有独立熔断器。Qwen3 服务没启动时，第一次失败
后 30 秒内直接走 CosyVoice/EdgeTTS，不再每段都吃一次 connection refused。

**硬件自动适配**：启动时读 `nvidia-smi`、`/proc/meminfo`，在显存紧张时缩短分段、
减少预取；多卡时把 ASR 放到空闲显存更多的卡。所有自动值都可被环境变量/配置文件覆盖。

**单实例**：`~/.cache/vas/assistant.lock` 使用 `flock`，systemd 和手动启动不会同时抢麦克风。

**配置优先级**：默认值 → `vas.env` 环境变量 → 硬件调参 → WebUI 保存的
`~/.config/vas/config.json`。

## 环境要求

- **系统**：Linux / Windows / macOS。音频 I/O 为可插拔后端（`AUDIO_BACKEND`，
  默认 `auto`）：Linux 且装有 ALSA/PipeWire 工具时走子进程（`arecord`/`pw-play`）；
  其余平台或工具缺失时自动改用 [miniaudio](https://pypi.org/project/miniaudio/)
  （wheel 自带 WASAPI/CoreAudio/ALSA 与解码器，零系统依赖，需 `pip install miniaudio`，
  即 extras 里的 `cross`）。Linux 既有行为不受影响。
- **Python**：≥ 3.10
- **音频**：麦克风 + 扬声器
- **可选**：ffmpeg（EdgeTTS 的 MP3→WAV 转换）、NVIDIA GPU
  （有 GPU 可启用 Qwen3-TTS，无 GPU 会回退到 CosyVoice/EdgeTTS）
- **模型**：ASR / TTS / 唤醒模型首次启动时自动检查并下载（也可手动按
  [docs/MODELS.md](docs/MODELS.md) 清单预下载）
- **OpenCode**：需安装并登录（唯一的 LLM 后端，见文首说明）

## 安装

```bash
git clone https://github.com/wdyun/ling.git
cd ling
./scripts/bootstrap.sh
source .venv/bin/activate
vas doctor
```

`bootstrap.sh` 会创建独立 `.venv`，默认安装 `asr,tts,mcp,dev,cross`。
`cross` 是 Windows / macOS 必需的跨平台音频后端（miniaudio），已包含在内；
Linux 上有 `arecord`/`pw-record` 时仍走子进程后端。
模型无需手动下载：首次运行 `vas auto`（或 `vas setup`）会自动检查并补齐。
产品视角的完整说明、用户旅程与问题自检见
[docs/PRODUCT.md](docs/PRODUCT.md)；部署细节见
[docs/DEPLOY.md](docs/DEPLOY.md)，TTS 推理优化记录见
[docs/PERFORMANCE.md](docs/PERFORMANCE.md)。

## 使用

```bash
vas health       # 后端健康状态
vas doctor       # 硬件/路径/服务排障
vas setup        # 一键准备：检查/下载缺失模型 + 通话链路自检
vas say "你好"   # 只 TTS 播报
vas auto         # 自动模式：唤醒 → 对话 → 播报
```

**普通机器开箱即用**：`vas auto` 启动时会自动检查语音链路模型
（SenseVoice / 唤醒 KWS），缺失就自动下载（交互终端会先询问，
systemd 等无人值守环境直接下载；`VAS_SETUP_AUTO=0` 可关闭）；
检测到 OpenCode 时还会幂等注册 voice-assistant MCP（LLM 靠它出声）；
然后逐项自检麦克风 → 唤醒 → 识别 → 播报 → LLM 会话；
识别链路不可用时会明确报错退出而不是带病运行。
`vas setup` 可单独做同样的检查与修复（`--check` 只检查、
`--yes` 免询问、`--smoke` 追加 TTS 冒烟合成）。

`vas auto` 启动后：

- 管理页面：`http://127.0.0.1:8765`
- 日志：`vas-auto.log`（默认 5MB × 3 份轮转）
- 对话记录：`~/.cache/vas/history.jsonl`

## systemd 部署

```bash
./scripts/install-systemd.sh --now
systemctl --user status vas.service
journalctl --user -u vas.service -f
```

仓库自带：

- `deploy/vas.service`：助手主进程；
- `deploy/qwen3-tts-worker@.service`：多卡 Qwen3-TTS worker（`@0` → 5289，`@1` → 5290）；
- `deploy/qwen3-tts.service`：旧单卡 unit（兼容保留，新安装会停用）；
- `deploy/cosyvoice-tts.service`：CosyVoice HTTP（5288）；
- `deploy/vas.env.example`：环境变量模板。

## 配置

所有参数可用环境变量配置，前缀 `VAS_`（兼容旧的 `VOICE_`）：

```bash
export VAS_TTS_BACKEND=edge         # 默认 edge（任何机器可用）| auto | qwen3 | cosyvoice
export VAS_QWEN3_TTS_URLS=http://127.0.0.1:5289,http://127.0.0.1:5290  # 双卡 worker
export VAS_TTS_PRIORITY=quality    # quality=音色优先 | latency=低延迟
export VAS_ASR_DEVICE=cuda:1       # cpu | cuda | cuda:0
export VAS_AUTOTUNE=1              # 硬件自动调参
export VAS_PRELOAD=1               # 启动时预加载所有模型
export VAS_WEBUI_PORT=8765
```

WebUI 保存的配置会写入 `~/.config/vas/config.json`，重启后保留。

## MCP 语音输出

MCP 只暴露一个工具：`tts_speak(text, tone='')`，把 LLM 写好的文本合成并
播放。切句、并行合成、流式播放和打断都由助手内部的 `StreamingSpeaker`
处理，LLM 不需要传 `wait` / `stop` / `voice`。麦克风、ASR、唤醒、打断、
音色管理、转写都属于助手应用本身（`vas auto` 和 WebUI），不开放给 MCP
客户端。

```bash
# stdio（OpenCode 自己拉起）
python -m vas.mcp_server

# HTTP（常驻服务）
vas mcp --http --port 8383
```

MCP 进程与主流程使用同一套 TTS 后端（Qwen3 / CosyVoice HTTP、Edge），
通过 HTTP worker 共享模型，不重复占显存。MCP 不打开麦克风，因此可以和
`vas auto` 同时运行。
如果想让 LLM 自己决定哪些内容值得朗读，设置 `VAS_SPEAK_VIA_MCP=1`：
自动模式不再朗读全部文字回复，改为由 LLM 调用 `tts_speak`。
完整说明见 [docs/MCP.md](docs/MCP.md)。

## 测试

```bash
pytest tests/
```

当前覆盖：配置/硬件调参、熔断、异步管道、状态与持久化、WebUI API、
MCP 工具、部署文件。

## 免责声明

本项目（灵 / Ling）仅供**学习与技术交流**使用，不构成任何商业用途或
生产环境建议。

- 使用本项目所产生的一切后果由使用者自行承担，开发者不对因使用或不使用
  本项目而导致的任何直接或间接损失负责。
- 本项目按「原样」提供，不含任何明示或暗示的担保，包括适销性、特定用途
  适用性的担保。
- 项目中可能涉及的第三方模型、语音合成服务、音色与素材，其版权归原作者所有；
  请勿将本项目或其素材用于任何商业用途，亦请勿用于侵犯他人权益的场景。
- 你需自行确保使用本项目符合所在司法辖区的法律法规。

如你使用本项目，即视为已阅读并同意本声明。
