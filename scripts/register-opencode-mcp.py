#!/usr/bin/env python3
"""把 voice-assistant MCP 服务幂等注册进 OpenCode 配置（CLI 封装）。

核心逻辑在 vas/mcp_register.py（vas setup / vas auto 启动时也会自动调用），
本文件保留独立命令行入口，行为不变：

  python3 scripts/register-opencode-mcp.py [--config PATH] [--dry-run]

  --config PATH   指定配置文件（默认 $OPENCODE_CONFIG，其次
                  ~/.config/opencode/opencode.jsonc / opencode.json）
  --dry-run       只演示会怎么改，不写盘
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vas.mcp_register import ensure_registered  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description='幂等注册 voice-assistant MCP 到 OpenCode 配置')
    ap.add_argument('--config', default=None, help='OpenCode 配置文件路径')
    ap.add_argument('--dry-run', action='store_true', help='只演示不写盘')
    args = ap.parse_args(argv)

    res = ensure_registered(config_path=args.config or '',
                            dry_run=args.dry_run)
    if res.state == 'already':
        print(f'✓ voice-assistant MCP 已注册，跳过：{res.path}')
    elif res.state == 'registered':
        print(f'✓ 已注册 voice-assistant MCP → {res.path}')
        print(f'  方式：{res.detail}')
    elif res.state == 'skipped':
        print(f'⚠️  {res.detail}')
        print(f'    （OpenCode 装好后再跑本脚本即可自动注册）')
    else:
        print(f'❌ {res.detail}')
    # 跳过不算失败（OpenCode 可能还没装）；只有 failed 返回非 0
    return 0 if res.state != 'failed' else 1


if __name__ == '__main__':
    sys.exit(main())