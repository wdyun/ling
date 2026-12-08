#!/usr/bin/env bash
# 创建独立虚拟环境并安装依赖。
# 用法： ./scripts/bootstrap.sh [venv路径]
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${1:-${VAS_VENV:-.venv}}"
PYTHON="${PYTHON:-python3}"

if [ ! -d "$VENV" ]; then
  echo "==> 创建虚拟环境 $VENV"
  "$PYTHON" -m venv "$VENV"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel
# webrtcvad 仍依赖 pkg_resources；setuptools>=81 已移除它
python -m pip install 'setuptools<81'

# 核心依赖 + 常用能力；只想要语音链路可以改成 ".[asr,tts]"
echo "==> 安装 ling（语音助手）（含 asr/tts/mcp/dev）"
pip install -e ".[asr,tts,mcp,dev]"

echo
echo "完成。启动："
echo "  source $VENV/bin/activate"
echo "  vas doctor"
echo "  vas auto"
