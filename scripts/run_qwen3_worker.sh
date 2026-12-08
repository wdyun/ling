#!/usr/bin/env bash
# 启动一个 Qwen3-TTS worker：索引 0 → cuda:0/5289，1 → cuda:1/5290。
set -euo pipefail
IDX="${1:?worker index required}"
PY="$HOME/qwen-tts-env/bin/python"
SERVER="$HOME/ling/scripts/qwen3_tts_server.py"
exec "$PY" "$SERVER" --device "cuda:${IDX}" --port "$((5289 + IDX))"
