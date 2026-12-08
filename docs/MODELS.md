# 模型清单与下载源 / Model Catalog & Download Sources

> 供部署参考（人和 AI 均可直接读取）。语音链路模型清单，含大小与国内下载源。
> For deployment reference (humans and AI alike): voice-chain models with sizes and mainland-China-friendly download sources.
>
> 💡 也可以不手动下载：`vas setup`（或首次 `vas auto`）会自动检查并按这里的
> 下载源补齐缺失模型。/ You can also run `vas setup` (or first `vas auto`)
> to auto-check and download everything listed below.

## 概览 / Overview

| 模型 / Model | 用途 / Purpose | 大小 / Size | 必需 / Required | 国内下载源 / CN Source |
|---|---|---|---|---|
| SenseVoiceSmall | 语音识别（ASR，默认）/ ASR (default) | 897M | ✅ 必需 / Required | ModelScope `iic/SenseVoiceSmall` |
| sherpa-onnx-kws-zipformer-wenetspeech-3.3M | 唤醒词 / Wake word (KWS) | 36M | ✅ 必需 / Required | GitHub releases (k2-fsa/sherpa-onnx) |
| Qwen3-TTS-12Hz-0.6B-Base | 本地 TTS（推荐，最小）/ Local TTS (recommended) | 2.4G | 可选 / Optional | ModelScope `Qwen/Qwen3-TTS-12Hz-0.6B-Base` |
| CosyVoice-300M-SFT | 本地 TTS（备选）/ Local TTS (alternative) | 5.4G | 可选 / Optional | ModelScope `iic/CosyVoice-300M-SFT` |
| EdgeTTS | 云端 TTS（免下载，需联网）/ Cloud TTS (no download) | 0 | 可选 / Optional | `pip install edge-tts` |
| faster-whisper-medium | 识别回退 / ASR fallback | 1.5G | 可选 / Optional | hf-mirror `Systran/faster-whisper-medium` |

TTS 三选一即可：全离线选 Qwen3-TTS 或 CosyVoice；能联网用 EdgeTTS（0 下载）。识别默认 SenseVoice，Whisper 仅作回退。
Pick one TTS backend: Qwen3-TTS or CosyVoice for fully offline; EdgeTTS (0 download) if online. ASR defaults to SenseVoice; Whisper is fallback only.

## 最小启动体积 / Minimum Footprint

- **~930MB**：SenseVoice + 唤醒词 + EdgeTTS（云端、需联网）/ SenseVoice + KWS + EdgeTTS (cloud, needs internet)
- **~3.3GB**：上述 + Qwen3-TTS-0.6B（全离线）/ plus Qwen3-TTS-0.6B (fully offline)
- 唤醒词可省（改按键说话），再少 36M。/ Wake word optional (push-to-talk), saving 36M.

## 下载命令 / Download Commands

国内优先 ModelScope（直连稳定）或 hf-mirror；GitHub 作补充。
Prefer ModelScope or hf-mirror in mainland China; GitHub as fallback.

```bash
# 识别（必需）/ ASR (required) — 目标路径见 config: asr.sensevoice_model
pip install -U modelscope
modelscope download --model iic/SenseVoiceSmall --local_dir ~/models/SenseVoiceSmall

# 唤醒词（必需）/ Wake word (required)
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2
tar jxvf sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2
# → 放到 ~/models/sherpa-kws/（路径见 config: wake.model_dir）

# 本地 TTS（三选一）/ Local TTS (pick one)
modelscope download --model Qwen/Qwen3-TTS-12Hz-0.6B-Base --local_dir ~/models/Qwen3-TTS-12Hz-0.6B-Base
# 或 / or:
modelscope download --model iic/CosyVoice-300M-SFT --local_dir ~/models/CosyVoice-300M-SFT

# 识别回退（可选）/ ASR fallback (optional)
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Systran/faster-whisper-medium
```

## 链接 / Links

- SenseVoice: https://www.modelscope.cn/models/iic/SenseVoiceSmall
- KWS: https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models
- Qwen3-TTS: https://www.modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-0.6B-Base
- CosyVoice: https://www.modelscope.cn/models/iic/CosyVoice-300M-SFT
- Whisper: https://hf-mirror.com/Systran/faster-whisper-medium

## 不属于语音链路的模型 / Not Part of the Voice Chain

- **Strata Qwen4（~54G）**：本机定制 q4 转换版，非公开下载，需用 Strata 工具链自行转换。/ Local custom q4 conversion, not publicly downloadable; convert it yourself with the Strata toolchain.

---
*核实日期 / Verified: 2026-12-08。模型实际默认路径以 `vas/config.py` 与 `~/.config/vas/config.json` 为准。/ Actual default paths per `vas/config.py` and `~/.config/vas/config.json`.*