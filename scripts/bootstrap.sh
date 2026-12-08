#!/usr/bin/env bash
# 创建独立虚拟环境并安装依赖。
# 用法： ./scripts/bootstrap.sh [venv路径]
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${1:-${VAS_VENV:-.venv}}"

# 项目要求 Python >= 3.10；系统 python3 可能还是 3.9（macOS 自带），
# 所以默认按版本从高到低挑一个可用的解释器。
pick_python() {
  local c
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    command -v "$c" >/dev/null 2>&1 || continue
    if "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
         >/dev/null 2>&1; then
      echo "$c"
      return 0
    fi
  done
  return 1
}

if [ -z "${PYTHON:-}" ]; then
  if ! PYTHON="$(pick_python)"; then
    echo "错误：需要 Python >= 3.10，但 PATH 里没有可用的解释器。" >&2
    echo "      可以显式指定：PYTHON=/path/to/python3.11 $0" >&2
    exit 1
  fi
elif ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
       >/dev/null 2>&1; then
  echo "错误：$PYTHON 版本过低，需要 Python >= 3.10。" >&2
  exit 1
fi
echo "==> 使用 $PYTHON ($("$PYTHON" -V 2>&1))"

if [ ! -d "$VENV" ]; then
  echo "==> 创建虚拟环境 $VENV"
  "$PYTHON" -m venv "$VENV"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel
# webrtcvad 仍依赖 pkg_resources；setuptools>=81 已移除它
python -m pip install 'setuptools<81'

# 核心依赖 + 常用能力；cross 提供 Windows/macOS 的本地音频 I/O
# （Linux 有 arecord/pw-record 时仍走子进程后端，装了也不冲突）
echo "==> 安装 ling（语音助手）（含 asr/tts/mcp/dev/cross）"
pip install -e ".[asr,tts,mcp,dev,cross]"

echo
echo "完成。启动："
echo "  source $VENV/bin/activate"
echo "  vas doctor"
echo "  vas auto"
