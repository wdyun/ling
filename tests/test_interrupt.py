# -*- coding: utf-8 -*-
"""MCP 打断 IPC（标志文件）测试。

主服务与 MCP 播放进程跨进程协作的核心原语：播放标记的写入/清理/失效，
打断请求的定向投递与过期清理。
"""
import json
import os
import time

import pytest


@pytest.fixture
def ipc(tmp_path, monkeypatch):
    # 所有标志文件都落在临时目录，不碰生产环境的 ~/.cache/vas/mcp
    monkeypatch.setenv('VAS_MCP_IPC_DIR', str(tmp_path))
    from vas import interrupt as ipc
    return ipc


class TestPlayFlag:
    def test_mark_and_is_playing(self, ipc):
        assert ipc.is_playing() is None
        token = ipc.mark_playing()
        assert token['pid'] == os.getpid()
        cur = ipc.is_playing()
        assert cur is not None
        assert cur['pid'] == os.getpid()

    def test_clear_playing(self, ipc):
        token = ipc.mark_playing()
        ipc.clear_playing(token)
        assert ipc.is_playing() is None

    def test_clear_other_token_keeps_file(self, ipc, tmp_path):
        """只允许播放进程清自己的标记，防止误删别人（或下一轮）的。"""
        ipc.mark_playing()
        ipc.clear_playing({'pid': os.getpid() + 1, 'ts': time.time()})
        assert (tmp_path / 'play.json').exists()
        assert ipc.is_playing() is not None

    def test_dead_pid_cleaned(self, ipc, tmp_path):
        """播放进程崩溃留下的死标记：自动清理，不误报"正在朗读"。"""
        (tmp_path / 'play.json').write_text(json.dumps(
            {'pid': 999999999, 'ts': time.time()}))
        assert ipc.is_playing() is None
        assert not (tmp_path / 'play.json').exists()

    def test_stale_ts_cleaned(self, ipc, tmp_path):
        (tmp_path / 'play.json').write_text(json.dumps(
            {'pid': os.getpid(), 'ts': time.time() - 100000}))
        assert ipc.is_playing() is None

    def test_corrupt_file_tolerated(self, ipc, tmp_path):
        (tmp_path / 'play.json').write_text('not json{{')
        assert ipc.is_playing() is None


class TestInterruptRequest:
    def test_request_without_playing(self, ipc, tmp_path):
        assert ipc.request_interrupt() is False
        assert not (tmp_path / 'interrupt.json').exists()

    def test_request_targets_player(self, ipc):
        ipc.mark_playing()
        assert ipc.request_interrupt() is True
        # 播放进程能消费到，且消费一次即删除
        assert ipc.consume_interrupt(os.getpid(), time.time()) is True
        assert ipc.consume_interrupt(os.getpid(), time.time()) is False

    def test_consume_wrong_pid_keeps_file(self, ipc):
        """别人进程的请求不能被误消费，真正的播放进程仍能收到。"""
        ipc.mark_playing()
        assert ipc.request_interrupt() is True
        assert ipc.consume_interrupt(os.getpid() + 1, time.time()) is False
        assert ipc.consume_interrupt(os.getpid(), time.time()) is True

    def test_consume_stale_request(self, ipc, tmp_path):
        """ts 早于本次播放开始的请求是上一轮残留：清理但不生效。"""
        token = ipc.mark_playing()
        (tmp_path / 'interrupt.json').write_text(json.dumps(
            {'pid': os.getpid(), 'ts': token['ts'] - 10}))
        assert ipc.consume_interrupt(os.getpid(), token['ts']) is False
        assert not (tmp_path / 'interrupt.json').exists()

    def test_request_after_player_gone(self, ipc, tmp_path):
        """播放进程已死：请求失败，不留下悬空文件。"""
        (tmp_path / 'play.json').write_text(json.dumps(
            {'pid': 999999999, 'ts': time.time()}))
        assert ipc.request_interrupt() is False
        assert not (tmp_path / 'interrupt.json').exists()