# -*- coding: utf-8 -*-
"""把 voice-assistant MCP 服务幂等注册进 OpenCode 配置。

背景：语音助手的 tts_speak 要通过 MCP 协议提供给 OpenCode，
OpenCode 需要在配置文件（opencode.jsonc / opencode.json）里有一个
"voice-assistant" 条目才会拉起它。手动改 JSONC 容易出错，这里自动完成。

调用方：
- `vas setup` / `vas auto` 启动时自动检查并注册（本模块）；
- `scripts/register-opencode-mcp.py` 保留为独立 CLI 入口（薄封装）。

设计要点：
- 幂等：mcp 下已存在 "voice-assistant" 条目时直接跳过，可反复执行；
- 安全：改动前先备份原文件；改动结果若解析失败，自动还原、不落盘；
- 保注释：采用文本插入，不动文件里其它任何内容（包括 // 注释）；
- 无依赖：只用 Python 标准库（脚本用系统 python3 跑时也要能 import）。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass

MCP_KEY = 'voice-assistant'


@dataclass
class McpRegisterResult:
    """注册结果。state: registered | already | skipped | failed"""
    state: str
    detail: str = ''
    path: str = ''

    @property
    def ok(self) -> bool:
        return self.state in ('registered', 'already')


# ─────────────────────────── 配置定位 ───────────────────────────

def repo_root() -> str:
    # vas/mcp_register.py 的上一级就是仓库根
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def candidate_config_paths() -> list[str]:
    """OpenCode 配置候选路径（按优先级）。OPENCODE_CONFIG 显式指定最优先。"""
    env = os.environ.get('OPENCODE_CONFIG')
    if env:
        return [os.path.expanduser(env)]
    base = os.environ.get(
        'XDG_CONFIG_HOME',
        os.path.join(os.path.expanduser('~'), '.config'),
    )
    # 桌面版可能用 opencode.json，CLI 版常见 opencode.jsonc，都认
    return [os.path.join(base, 'opencode', 'opencode.jsonc'),
            os.path.join(base, 'opencode', 'opencode.json')]


def default_config_path() -> str:
    """选已存在的配置；都不存在时返回首选（jsonc），由调用方跳过。"""
    for p in candidate_config_paths():
        if os.path.isfile(p):
            return p
    return candidate_config_paths()[0]


# ─────────────────────────── JSONC 处理 ───────────────────────────

def strip_jsonc(text: str) -> str:
    """去掉 // 行注释与 /* */ 块注释（字符串感知），仅用于校验。"""
    out: list[str] = []
    i, n, in_str = 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == '\\' and i + 1 < n:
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
            elif c == '/' and i + 1 < n and text[i + 1] == '/':
                while i < n and text[i] != '\n':
                    i += 1
            elif c == '/' and i + 1 < n and text[i + 1] == '*':
                i += 2
                while i + 1 < n and not (text[i] == '*' and text[i + 1] == '/'):
                    i += 1
                i += 2
            else:
                out.append(c)
                i += 1
    return ''.join(out)


def validate(text: str) -> None:
    """宽松校验：去注释、去尾逗号后解析；失败抛异常。"""
    s = strip_jsonc(text)
    s = re.sub(r',(\s*[}\]])', r'\1', s)
    json.loads(s)


def build_entry(indent: str, py: str, server: str) -> str:
    """生成 voice-assistant 条目文本（不带尾逗号）。indent 为本键的缩进。"""
    i2 = indent + '  '
    return (
        f'{indent}"{MCP_KEY}": {{\n'
        f'{i2}"type": "local",\n'
        f'{i2}"command": [{json.dumps(py)}, {json.dumps(server)}],\n'
        f'{i2}"enabled": true,\n'
        f'{i2}// tts_speak 会阻塞到整段话播完，默认 5 秒不够\n'
        f'{i2}"timeout": 600000\n'
        f'{indent}}}'
    )


def _line_indent(text: str, idx: int) -> str:
    line_start = text.rfind('\n', 0, idx) + 1
    nl = text.find('\n', idx)
    line = text[line_start:nl if nl != -1 else len(text)]
    m = re.match(r'^(\s*)', line)
    return m.group(1) if m else ''


def insert_mcp(text: str, py: str, server: str) -> tuple[str, str]:
    """把 voice-assistant 条目插进 text，返回 (新文本, 动作说明)。"""
    m = re.search(r'"mcp"\s*:\s*\{', text)
    if m:
        brace = m.end() - 1  # '{' 的位置
        mcp_indent = _line_indent(text, m.start())
        key_indent = mcp_indent + '  '
        entry = build_entry(key_indent, py, server)
        after = text[brace + 1:]
        if after.lstrip().startswith('}'):
            # 空 mcp：{ }  ->  展开成多行并放入条目
            close = brace + 1 + after.index('}')
            new = (text[:brace + 1]
                   + '\n' + entry
                   + '\n' + mcp_indent
                   + text[close:])
            return new, '填入已有的空 mcp 块'
        # 非空 mcp：作为第一个键插入（带尾逗号）
        new = (text[:brace + 1]
               + '\n' + entry + ','
               + text[brace + 1:])
        return new, '插入到已有 mcp 块'

    # 没有 mcp 块：在根对象开头新建一个
    root = text.index('{')
    top_indent = '  '
    key_indent = top_indent + '  '
    entry = build_entry(key_indent, py, server)
    after = text[root + 1:]
    comma = '' if after.lstrip().startswith('}') else ','
    block = (top_indent + '"mcp": {\n'
             + entry + '\n'
             + top_indent + '}' + comma)
    new = text[:root + 1] + '\n' + block + text[root + 1:]
    return new, '新建 mcp 块'


# ─────────────────────────── 对外接口 ───────────────────────────

def status(config_path: str = '') -> dict:
    """只读检查：配置是否存在、voice-assistant 是否已注册。"""
    path = os.path.expanduser(config_path) if config_path \
        else default_config_path()
    if not os.path.isfile(path):
        return {'path': path, 'exists': False, 'registered': False}
    try:
        with open(path, encoding='utf-8') as f:
            text = f.read()
    except OSError as e:
        return {'path': path, 'exists': True, 'registered': False,
                'error': str(e)[:120]}
    return {'path': path, 'exists': True,
            'registered': bool(re.search(r'"%s"\s*:' % MCP_KEY, text))}


def ensure_registered(config_path: str = '',
                      dry_run: bool = False) -> McpRegisterResult:
    """幂等注册 voice-assistant MCP；已注册直接返回 already。

    配置不存在 → skipped（OpenCode 还没装，装好后再跑会自动注册）；
    插入/校验/写盘失败 → failed（原文件不落盘）。
    """
    st = status(config_path)
    path = st['path']
    if st.get('registered'):
        return McpRegisterResult('already', '已注册', path)
    if not st['exists']:
        return McpRegisterResult(
            'skipped',
            '未找到 OpenCode 配置（%s），装好 OpenCode 后会自动注册' % path,
            path)

    root = repo_root()
    py = os.path.join(root, '.venv', 'bin', 'python')
    server = os.path.join(root, 'vas', 'mcp_server.py')
    note = '' if os.path.isfile(py) else \
        '注意：仓库 .venv 不存在，MCP 待 bootstrap.sh 建好后生效'

    try:
        with open(path, encoding='utf-8') as f:
            text = f.read()
    except OSError as e:
        return McpRegisterResult('failed', '无法读取配置: %s' % str(e)[:120], path)

    try:
        new_text, action = insert_mcp(text, py, server)
        validate(new_text)
    except Exception as e:  # noqa: BLE001
        return McpRegisterResult(
            'failed', '插入/校验失败（%s: %s），未改动原文件'
            % (type(e).__name__, str(e)[:100]), path)

    if dry_run:
        return McpRegisterResult('registered',
                                 '[dry-run] 将%s，未写盘' % action, path)
    try:
        bak = path + '.bak-' + time.strftime('%Y%m%d-%H%M%S')
        shutil.copy2(path, bak)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(new_text)
    except OSError as e:
        return McpRegisterResult('failed', '写盘失败: %s' % str(e)[:120], path)
    detail = '%s；备份 %s' % (action, os.path.basename(bak))
    if note:
        detail += '；%s' % note
    return McpRegisterResult('registered', detail, path)