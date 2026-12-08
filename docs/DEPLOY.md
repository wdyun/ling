# 部署与环境隔离

本项目默认把「助手进程」和「TTS 模型服务」分开：

```
systemd --user
├── vas.service               # 麦克风/ASR/LLM/播放/WebUI
├── qwen3-tts-worker@0.service # Qwen3-TTS cuda:0（5289）
├── qwen3-tts-worker@1.service # Qwen3-TTS cuda:1（5290）
└── cosyvoice-tts.service      # 可选：CosyVoice HTTP（5288）
```

好处：

- 模型服务常驻，启动助手时不用反复加载/卸载模型；
- TTS 服务挂了不会拖垮助手，助手侧有熔断和回退；
- 助手进程只装自己需要的依赖，Python 环境互不污染。

## 1. 创建独立环境

```bash
git clone https://github.com/wdyun/ling.git ~/ling
cd ~/ling
./scripts/bootstrap.sh
source .venv/bin/activate
vas doctor
```

`bootstrap.sh` 默认安装 `asr,tts,mcp,dev,cross`（`cross` = miniaudio
跨平台音频 I/O，Windows / macOS 必需）。只想要最小核心：

```bash
pip install -e .
```

只装语音识别/云端 TTS：

```bash
pip install -e ".[asr,tts]"
```

## 2. 配置

```bash
mkdir -p ~/.config/vas
cp deploy/vas.env.example ~/.config/vas/vas.env
$EDITOR ~/.config/vas/vas.env
```

优先级从低到高：

1. 代码默认值
2. `~/.config/vas/vas.env` 环境变量
3. 硬件自动调参（仅覆盖未显式设置的字段）
4. WebUI 保存的 `~/.config/vas/config.json`

## 3. 安装 systemd 服务

```bash
./scripts/install-systemd.sh --now
systemctl --user status vas.service
journalctl --user -u vas.service -f
```

如果系统没有 `~/qwen-tts-env` 或 `~/bin/cosyvoice-tts-server`，
对应 unit 会被跳过；助手会自动按可用后端回退到 EdgeTTS。

### 双卡 TTS

`install-systemd.sh` 会根据 `nvidia-smi -L` 的 GPU 数量启用
`qwen3-tts-worker@0..N-1`，并写入：

```bash
VAS_QWEN3_TTS_URLS=http://127.0.0.1:5289,http://127.0.0.1:5290
```

助手侧的 `Qwen3Pool` 会按段轮询 worker，`StreamingSpeaker` 用多个合成线程
并发调用、按段号保序播放。显存紧张时可以把 ASR 放回 CPU：

```bash
VAS_ASR_DEVICE=cpu
```

如果某张卡显存不够，对应 worker 会启动失败/反复重启，熔断器会自动跳过它，
不影响另一张卡工作。

## 4. 硬件自动适配

启动时探测 CPU 核数、内存、NVIDIA 显存，自动决定：

- ASR 放 CPU 还是 GPU；
- 分段长度、预取深度、播放队列；
- TTS 默认优先级（`quality` 音色优先 / `latency` 低延迟优先）。

查看结果：

```bash
vas doctor
```

WebUI 的「系统」页也会显示探测结果和自动调参原因。

## 5. 单实例与日志

- 助手启动时会对 `~/.cache/vas/assistant.lock` 加 `flock`，重复启动会直接退出；
- 日志使用 `RotatingFileHandler`，默认 5MB × 3 份，路径 `vas-auto.log`；
- 对话记录追加到 `~/.cache/vas/history.jsonl`，可在 WebUI 清空。

## 6. 常见问题

**Q: 端口 8765 被占用？**
在 `vas.env` 里设置 `VAS_WEBUI_PORT=9000`，或直接改 `deploy/vas.service`。

**Q: 想强制用 CosyVoice / Qwen3？**
设置 `VAS_TTS_BACKEND=cosyvoice` 或 `VAS_TTS_BACKEND=qwen3`；`auto` 会按硬件和优先级排序。

**Q: GPU 显存不够？**
设置 `VAS_ASR_DEVICE=cpu`，并把 `VAS_TTS_PRIORITY=latency`；自动调参也会在显存紧张时收紧预取。
