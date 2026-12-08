#!/usr/bin/env bash
# 下载语音链路模型（SenseVoice 识别 + KWS 唤醒词，均可断点续跑）。
# 用法： ./scripts/download-models.sh [--whisper] [--kws-only|--asr-only]
# 模型清单与大小见 docs/MODELS.md；目标路径与 vas/config.py 默认值一致。
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VAS_VENV:-.venv}"
PYTHON="$VENV/bin/python"
MODEL_ROOT="${VAS_MODEL_ROOT:-$HOME/models}"
SENSEVOICE_DIR="$MODEL_ROOT/models/iic--SenseVoiceSmall/snapshots/master"
KWS_ROOT="$MODEL_ROOT/sherpa-kws"
KWS_DIR="$KWS_ROOT/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
KWS_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2"
WHISPER_DIR="$MODEL_ROOT/faster-whisper-medium"

WITH_WHISPER=0
DO_ASR=1
DO_KWS=1
for arg in "$@"; do
  case "$arg" in
    --whisper)  WITH_WHISPER=1 ;;
    --asr-only) DO_KWS=0 ;;
    --kws-only) DO_ASR=0 ;;
    *) echo "未知参数：$arg" >&2; exit 1 ;;
  esac
done

if [ ! -x "$PYTHON" ]; then
  echo "未找到 $VENV，请先运行 ./scripts/bootstrap.sh" >&2
  exit 1
fi
mkdir -p "$MODEL_ROOT"
"$PYTHON" -m pip install -q -U modelscope

# ── SenseVoice（ASR，~900MB，ModelScope 国内直连）──
if [ "$DO_ASR" = 1 ]; then
  if [ -f "$SENSEVOICE_DIR/model.pt" ]; then
    echo "==> SenseVoice 已存在，跳过：$SENSEVOICE_DIR"
  else
    echo "==> 下载 SenseVoice（~900MB）→ $SENSEVOICE_DIR"
    "$VENV/bin/modelscope" download --model iic/SenseVoiceSmall \
      --local_dir "$SENSEVOICE_DIR"
  fi
fi

# ── KWS 唤醒词（36MB，GitHub release）──
if [ "$DO_KWS" = 1 ]; then
  if [ -d "$KWS_DIR" ]; then
    echo "==> KWS 已存在，跳过：$KWS_DIR"
  else
    echo "==> 下载 KWS 唤醒模型（36MB）"
    # ModelScope 镜像国内直连快；失败再走 GitHub + 加速镜像
    if ! "$VENV/bin/modelscope" download \
        --model pkufool/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01 \
        --local_dir "$KWS_DIR"; then
      tmp="$(mktemp -d)"
      curl -L --retry 2 --connect-timeout 8 -o "$tmp/kws.tar.bz2" "$KWS_URL" \
        || curl -L --retry 3 -o "$tmp/kws.tar.bz2" "https://gh-proxy.com/$KWS_URL"
      mkdir -p "$KWS_ROOT"
      tar -jxf "$tmp/kws.tar.bz2" -C "$KWS_ROOT"
      rm -rf "$tmp"
    fi
  fi
fi

# ── Whisper 回退（可选，~1.5GB，hf-mirror）──
if [ "$WITH_WHISPER" = 1 ]; then
  if [ -d "$WHISPER_DIR" ] && [ -n "$(ls -A "$WHISPER_DIR" 2>/dev/null)" ]; then
    echo "==> Whisper 已存在，跳过：$WHISPER_DIR"
  else
    echo "==> 下载 faster-whisper-medium（~1.5GB，hf-mirror）"
    HF_BIN="$VENV/bin/huggingface-cli"
    [ -x "$HF_BIN" ] || HF_BIN="$VENV/bin/hf"
    HF_ENDPOINT=https://hf-mirror.com "$HF_BIN" download \
      Systran/faster-whisper-medium --local-dir "$WHISPER_DIR"
  fi
fi

echo
echo "完成。验证："
echo "  $VENV/bin/vas doctor"