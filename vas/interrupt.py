# -*- coding: utf-8 -*-
"""MCP 朗读进程 ↔ 主服务之间的打断 IPC（标志文件）。

背景：MCP 模式下 tts_speak 的播放发生在 OpenCode 拉起的独立 MCP 进程里，
而麦克风由主服务（vas auto）独占，播放进程自己听不到打断词。约定两个
标志文件完成跨进程协作：

  play.json       播放进程在播放期间写入 {"pid", "ts"}；
                  主服务轮询它来发现"有人正在朗读"。
  interrupt.json  主服务命中打断词时写入 {"pid", "ts"}；
                  播放进程轮询它来决定停播。

ts 用来排除过期请求：早于本次播放开始时间的打断请求视为残留，直接清理。
写入一律走「临时文件 + os.replace」，读方不会看到半截 JSON。
"""
from __future__ import annotations

import json
import os
import tempfile
import time


def _dir() -> str:
    d = os.environ.get('VAS_MCP_IPC_DIR')
    if d:
        return d
    return os.path.expanduser('~/.cache/vas/mcp')


def _path(name: str) -> str:
    return os.path.join(_dir(), name)


def _read(name: str) -> dict | None:
    try:
        with open(_path(name), encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _write(name: str, data: dict) -> None:
    d = _dir()
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix='.tmp-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        os.replace(tmp, _path(name))
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _unlink(name: str) -> None:
    try:
        os.unlink(_path(name))
    except OSError:
        pass


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


#: play.json 超过这个时长没有更新视为残留（播放上限 10 分钟 + 余量）
_MAX_AGE = 900.0


# ─────────────────────────── 播放进程一侧 ───────────────────────────

def mark_playing() -> dict:
    """播放进程：标记"开始朗读"，返回令牌（含 pid/ts）。"""
    token = {'pid': os.getpid(), 'ts': time.time()}
    _write('play.json', token)
    return token


def clear_playing(token: dict) -> None:
    """播放进程：标记"朗读结束"。只删自己写的，避免误删下一轮。"""
    cur = _read('play.json')
    if cur and cur.get('pid') == token.get('pid'):
        _unlink('play.json')


def consume_interrupt(pid: int, since: float) -> bool:
    """播放进程：检查是否有针对自己的打断请求（有则消费并删除）。

    since 为本次播放的开始时间；比它早的请求是上一轮残留，清理掉但不生效。
    """
    req = _read('interrupt.json')
    if not req:
        return False
    try:
        same_pid = int(req.get('pid') or -1) == int(pid)
    except (TypeError, ValueError):
        return False
    if not same_pid:
        return False        # 不是给我的，留给真正的播放进程
    try:
        stale = float(req.get('ts') or 0) < since - 0.5
    except (TypeError, ValueError):
        stale = True
    _unlink('interrupt.json')
    return not stale


# ─────────────────────────── 主服务一侧 ───────────────────────────

def is_playing() -> dict | None:
    """主服务：查询是否有 MCP 朗读正在进行；顺手清理残留标记。"""
    tok = _read('play.json')
    if not tok:
        return None
    try:
        age = time.time() - float(tok.get('ts') or 0)
    except (TypeError, ValueError):
        age = _MAX_AGE + 1
    if not _pid_alive(tok.get('pid')) or age > _MAX_AGE:
        _unlink('play.json')
        return None
    return tok


def request_interrupt() -> bool:
    """主服务：请求停止当前朗读。没人在播时返回 False。"""
    tok = is_playing()
    if tok is None:
        return False
    _write('interrupt.json', {'pid': tok.get('pid'), 'ts': time.time()})
    return True