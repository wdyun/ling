#!/usr/bin/env python3
"""把 voice-assistant MCP 服务幂等注册进 OpenCode 配置。

背景：语音助手的 tts_speak 等工具要通过 MCP 协议提供给 OpenCode，
OpenCode 需要在配置文件（默认 ~/.config/opencode/opencode.jsonc）里有
一个 "voice-assistant" 条目才会拉起它。手动改 JSONC 容易出错，本脚本在
项目初始化时自动完成注册。

设计要点：
- 幂等：mcp 下已存在 "voice-assistant" 条目时直接跳过，可反复执行；
- 安全：改动前先备份原文件；改动结果若解析失败，自动还原、不落盘；
- 保注释：采用文本插入，不动文件里其它任何内容（包括 // 注释）；
- 无依赖：只用 Python 标准库。

用法：
  python3 scripts/register-opencode-mcp.py [--config PATH] [--dry-run]

  --config PATH   指定配置文件（默认 $OPENCODE_CONFIG 或
                  ~/.config/opencode/opencode.jsonc）
  --dry-run       只演示会怎么改，不写盘
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time


def repo_root() -> str:
    # scripts/register-opencode-mcp.py 的上一级就是仓库根
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_config_path() -> str:
    env = os.environ.get("OPENCODE_CONFIG")
    if env:
        return os.path.expanduser(env)
    base = os.environ.get(
        "XDG_CONFIG_HOME",
        os.path.join(os.path.expanduser("~"), ".config"),
    )
    return os.path.join(base, "opencode", "opencode.jsonc")


def strip_jsonc(text: str) -> str:
    """去掉 // 行注释与 /* */ 块注释（字符串感知），仅用于校验。"""
    out: list[str] = []
    i, n, in_str = 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        else:
            if c == '"':
                in_str = True
                out.append(c)
                i += 1
            elif c == "/" and i + 1 < n and text[i + 1] == "/":
                while i < n and text[i] != "\n":
                    i += 1
            elif c == "/" and i + 1 < n and text[i + 1] == "*":
                i += 2
                while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                    i += 1
                i += 2
            else:
                out.append(c)
                i += 1
    return "".join(out)


def validate(text: str) -> None:
    """宽松校验：去注释、去尾逗号后解析；失败抛异常。"""
    s = strip_jsonc(text)
    s = re.sub(r",(\s*[}\]])", r"\1", s)
    json.loads(s)


def build_entry(indent: str, py: str, server: str) -> str:
    """生成 voice-assistant 条目文本（不带尾逗号）。indent 为本键的缩进。"""
    i2 = indent + "  "
    return (
        f'{indent}"voice-assistant": {{\n'
        f'{i2}"type": "local",\n'
        f'{i2}"command": [{json.dumps(py)}, {json.dumps(server)}],\n'
        f'{i2}"enabled": true,\n'
        f"{i2}// tts_speak 会阻塞到整段话播完，默认 5 秒不够\n"
        f'{i2}"timeout": 600000\n'
        f"{indent}}}"
    )


def _line_indent(text: str, idx: int) -> str:
    line_start = text.rfind("\n", 0, idx) + 1
    line = text[line_start:text.find("\n", idx) if text.find("\n", idx) != -1 else len(text)]
    m = re.match(r"^(\s*)", line)
    return m.group(1) if m else ""


def insert_mcp(text: str, py: str, server: str) -> tuple[str, str]:
    """把 voice-assistant 条目插进 text，返回 (新文本, 动作说明)。"""
    m = re.search(r'"mcp"\s*:\s*\{', text)
    if m:
        brace = m.end() - 1  # '{' 的位置
        mcp_indent = _line_indent(text, m.start())
        key_indent = mcp_indent + "  "
        entry = build_entry(key_indent, py, server)
        after = text[brace + 1:]
        if after.lstrip().startswith("}"):
            # 空 mcp：{ }  ->  展开成多行并放入条目
            close = brace + 1 + after.index("}")
            new = (text[:brace + 1]
                   + "\n" + entry
                   + "\n" + mcp_indent
                   + text[close:])
            return new, "填入已有的空 mcp 块"
        # 非空 mcp：作为第一个键插入（带尾逗号）
        new = (text[:brace + 1]
               + "\n" + entry + ","
               + text[brace + 1:])
        return new, "插入到已有 mcp 块"

    # 没有 mcp 块：在根对象开头新建一个
    root = text.index("{")
    top_indent = "  "
    key_indent = top_indent + "  "
    entry = build_entry(key_indent, py, server)
    after = text[root + 1:]
    comma = "" if after.lstrip().startswith("}") else ","
    block = (top_indent + '"mcp": {\n'
             + entry + "\n"
             + top_indent + "}" + comma)
    new = text[:root + 1] + "\n" + block + text[root + 1:]
    return new, "新建 mcp 块"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="幂等注册 voice-assistant MCP 到 OpenCode 配置")
    ap.add_argument("--config", default=None, help="OpenCode 配置文件路径")
    ap.add_argument("--dry-run", action="store_true", help="只演示不写盘")
    args = ap.parse_args(argv)

    cfg_path = os.path.expanduser(args.config or default_config_path())
    root = repo_root()
    py = os.path.join(root, ".venv", "bin", "python")
    server = os.path.join(root, "vas", "mcp_server.py")

    if not os.path.isfile(cfg_path):
        print(f"⚠️  未找到 OpenCode 配置：{cfg_path}，跳过 MCP 注册")
        print("    （OpenCode 装好后再跑本脚本即可自动注册）")
        return 0

    with open(cfg_path, encoding="utf-8") as f:
        text = f.read()

    if re.search(r'"voice-assistant"\s*:', text):
        print(f"✓ voice-assistant MCP 已注册，跳过：{cfg_path}")
        return 0

    if not os.path.isfile(py):
        print(f"⚠️  未找到 venv python：{py}（请先跑 scripts/bootstrap.sh）；"
              f"仍先写配置，待 venv 建好即生效")

    try:
        new_text, action = insert_mcp(text, py, server)
    except Exception as e:  # noqa: BLE001
        print(f"❌ 插入失败（{type(e).__name__}: {e}），未改动原文件")
        return 1

    try:
        validate(new_text)
    except Exception as e:  # noqa: BLE001
        print(f"❌ 改动结果校验未通过（{e}），为安全起见未写入")
        return 1

    if args.dry_run:
        print(f"[dry-run] 将{action} → {cfg_path}")
        return 0

    bak = cfg_path + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
    shutil.copy2(cfg_path, bak)
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(new_text)
    print(f"✓ 已注册 voice-assistant MCP → {cfg_path}")
    print(f"  方式：{action}；原文件备份：{bak}")
    return 0


if __name__ == "__main__":
    sys.exit(main())