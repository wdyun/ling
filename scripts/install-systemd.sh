#!/usr/bin/env bash
# 安装/更新 systemd user units。
# 用法： ./scripts/install-systemd.sh [--now] [--skip-opencode]
# 会根据 nvidia-smi 的 GPU 数量启用 qwen3-tts-worker@0..N-1。
#   --now           安装后立即重启相关服务
#   --skip-opencode 跳过把 voice-assistant MCP 注册进 OpenCode
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

NOW=0
SKIP_OPENCODE=0
for _arg in "$@"; do
  case "$_arg" in
    --now) NOW=1 ;;
    --skip-opencode) SKIP_OPENCODE=1 ;;
    *) echo "未知参数：$_arg（可用：--now、--skip-opencode）" ;;
  esac
done
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
ENV_DIR="$HOME/.config/vas"
mkdir -p "$UNIT_DIR" "$ENV_DIR"

cp deploy/vas.service "$UNIT_DIR/vas.service"
cp deploy/vas-mcp.service "$UNIT_DIR/vas-mcp.service"

# 旧单实例 unit（5289）迁移到模板 worker，避免端口冲突
if systemctl --user is-enabled qwen3-tts.service >/dev/null 2>&1; then
  systemctl --user disable --now qwen3-tts.service >/dev/null 2>&1 || true
fi

cp deploy/qwen3-tts-worker@.service "$UNIT_DIR/qwen3-tts-worker@.service"
cp deploy/qwen3-tts.service "$UNIT_DIR/qwen3-tts.service"
systemctl --user daemon-reload

if [ ! -f "$ENV_DIR/vas.env" ]; then
  cp deploy/vas.env.example "$ENV_DIR/vas.env"
  echo "已创建 $ENV_DIR/vas.env（可按需修改）"
fi

# 探测 GPU 数量
GPU_COUNT=0
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_COUNT="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
fi

if [ "${GPU_COUNT:-0}" -ge 1 ] && [ -x "$HOME/qwen-tts-env/bin/python" ]; then
  URLS=""
  for i in $(seq 0 $((GPU_COUNT - 1))); do
    systemctl --user enable "qwen3-tts-worker@$i.service" >/dev/null
    if [ "$NOW" = 1 ]; then
      systemctl --user restart "qwen3-tts-worker@$i.service"
    fi
    URLS="${URLS}${URLS:+,}http://127.0.0.1:$((5289 + i))"
  done
  # 把多 worker 地址写入环境文件（不覆盖已有配置）
  if ! grep -q '^VAS_QWEN3_TTS_URLS=' "$ENV_DIR/vas.env"; then
    {
      echo ''
      echo '# Qwen3-TTS workers（install-systemd.sh 自动生成）'
      echo "VAS_QWEN3_TTS_URLS=${URLS}"
    } >> "$ENV_DIR/vas.env"
  fi
  echo "已启用 ${GPU_COUNT} 个 Qwen3-TTS worker: ${URLS}"
else
  echo "⚠️  未启用 Qwen3 worker：需要 nvidia-smi 和 ~/qwen-tts-env/bin/python"
fi

# 如果还没有 venv，提示先跑 bootstrap
if [ ! -x "$ROOT/.venv/bin/vas" ]; then
  echo "⚠️  未找到 $ROOT/.venv/bin/vas，请先运行 ./scripts/bootstrap.sh"
fi

if [ -x "$ROOT/.venv/bin/vas" ]; then
  # 默认不设开机自启：由用户在控制台设置页勾选（或手动 enable）
  systemctl --user disable vas.service >/dev/null 2>&1 || true
  echo "==> 未设置开机自启（默认关闭）。如需自启：控制台设置页勾选，或 systemctl --user enable vas.service"
  if [ "$NOW" = 1 ]; then
    systemctl --user restart vas.service
  fi
else
  echo "⚠️  跳过 vas.service 设置：缺少 $ROOT/.venv/bin/vas"
fi

# 把 voice-assistant MCP 注册进 OpenCode（幂等；--skip-opencode 可跳过）
if [ "$SKIP_OPENCODE" = 1 ]; then
  echo "==> 已跳过 OpenCode MCP 注册（--skip-opencode）"
elif python3 "$ROOT/scripts/register-opencode-mcp.py"; then
  :
else
  echo "⚠️  OpenCode MCP 注册未成功（可手动跑 scripts/register-opencode-mcp.py，或 --skip-opencode 跳过）"
fi

echo
echo "状态： systemctl --user status vas.service"
echo "日志： journalctl --user -u vas.service -f"
echo "页面： http://127.0.0.1:${VAS_WEBUI_PORT:-8765}"
echo "MCP ： vas-mcp.service（仅语音输出，可与 vas.service 同时运行，见 docs/MCP.md）"
