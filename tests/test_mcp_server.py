# -*- coding: utf-8 -*-
"""MCP 服务测试：只暴露 tts_speak(text, tone)。

切分、并行合成、流式播放交给 StreamingSpeaker；这里用替身验证
MCP 层只负责把完整文本交给内部管道，并等待本轮结束。
"""
import asyncio
import json
import os
import threading
import time

import pytest

from vas import mcp_server


class FakeSynth:
    def close(self):
        pass


class FakeSpeaker:
    """记录调用顺序的替身，不真正合成/播放。

    block=True 时 wait() 阻塞到 stop() 被调用，模拟真实播放中的打断。
    """

    def __init__(self, ok=True, delay=0.0, block=False):
        self.calls = []
        self.ok = ok
        self.delay = delay
        self.block = block
        self.stopped = threading.Event()

    def reset(self):
        self.calls.append(('reset',))

    def push(self, text):
        self.calls.append(('push', text))

    def finish(self):
        self.calls.append(('finish',))

    def wait(self, timeout=None):
        self.calls.append(('wait', timeout))
        if self.block:
            self.stopped.wait(timeout if timeout else 5)
        elif self.delay:
            time.sleep(self.delay)
        return self.ok

    def stop(self):
        self.calls.append(('stop',))
        self.stopped.set()


@pytest.fixture
def svc(tmp_path, monkeypatch):
    # IPC 标志文件重定向到临时目录，别碰生产环境的 ~/.cache/vas/mcp
    monkeypatch.setenv('VAS_MCP_IPC_DIR', str(tmp_path))
    speaker = FakeSpeaker()
    s = mcp_server.TtsService(synth=FakeSynth(), speaker=speaker)
    yield s, speaker
    s.close()


class TestToolRegistration:
    def test_only_tts_speak(self):
        tools = asyncio.run(mcp_server.mcp.list_tools())
        assert {t.name for t in tools} == {'tts_speak'}

    def test_schema_only_text_and_tone(self):
        tools = asyncio.run(mcp_server.mcp.list_tools())
        schema = tools[0].input_schema
        assert set(schema['properties']) == {'text', 'tone'}


class TestSpeak:
    def test_empty_text_rejected(self, svc):
        s, speaker = svc
        assert s.speak('   ')['ok'] is False
        assert speaker.calls == []

    def test_text_goes_through_speaker_pipeline(self, svc):
        s, speaker = svc
        result = s.speak('你好，世界')

        assert result['ok'] is True
        assert ('push', '你好，世界') in speaker.calls
        assert ('finish',) in speaker.calls
        assert any(c[0] == 'wait' for c in speaker.calls)
        # reset 必须在 push 之前，保证上一轮残留不会串进来
        assert speaker.calls[0] == ('reset',)

    def test_tone_is_accepted(self, svc):
        s, _ = svc
        result = s.speak('好的', tone='开心')

        assert result['ok'] is True
        assert result['tone'] == '开心'

    def test_failure_reported_and_stopped(self, tmp_path, monkeypatch):
        monkeypatch.setenv('VAS_MCP_IPC_DIR', str(tmp_path))
        speaker = FakeSpeaker(ok=False)
        s = mcp_server.TtsService(synth=FakeSynth(), speaker=speaker)

        result = s.speak('你好')

        assert result['ok'] is False
        assert ('stop',) in speaker.calls
        s.close()

    def test_stop_is_internal_not_a_tool_param(self, svc):
        s, speaker = svc

        # stop() 仍保留给应用侧调用，但不在工具参数里
        assert s.stop() == {'ok': True}
        assert ('stop',) in speaker.calls


class TestSpeakInterrupt:
    """播放期间收到主服务的打断请求：立即停播并返回 interrupted。"""

    def test_interrupt_stops_playback(self, tmp_path, monkeypatch):
        monkeypatch.setenv('VAS_MCP_IPC_DIR', str(tmp_path))
        speaker = FakeSpeaker(block=True)
        s = mcp_server.TtsService(synth=FakeSynth(), speaker=speaker)

        def interrupt_soon():
            time.sleep(0.3)
            from vas import interrupt as ipc
            assert ipc.request_interrupt() is True

        threading.Thread(target=interrupt_soon, daemon=True).start()
        try:
            result = s.speak('这是一段会被打断的较长朗读内容。')
        finally:
            s.close()

        assert result['ok'] is False
        assert result.get('interrupted') is True
        assert speaker.stopped.is_set()          # 播放确实被终止
        assert ('stop',) in speaker.calls
        # 播完/打断后播放标记要清掉，别让主服务误以为还在朗读
        assert not (tmp_path / 'play.json').exists()
        assert not (tmp_path / 'interrupt.json').exists()

    def test_play_flag_written_and_cleared(self, tmp_path, monkeypatch):
        monkeypatch.setenv('VAS_MCP_IPC_DIR', str(tmp_path))
        speaker = FakeSpeaker()
        s = mcp_server.TtsService(synth=FakeSynth(), speaker=speaker)

        result = s.speak('你好')

        assert result['ok'] is True
        assert not (tmp_path / 'play.json').exists()
        s.close()

    def test_stale_interrupt_ignored(self, tmp_path, monkeypatch):
        """上一轮残留的打断请求（ts 早于本次播放）不应停掉本次播放。"""
        monkeypatch.setenv('VAS_MCP_IPC_DIR', str(tmp_path))
        speaker = FakeSpeaker()          # wait 立即返回，不阻塞
        s = mcp_server.TtsService(synth=FakeSynth(), speaker=speaker)
        # 伪造一个"很早以前"的打断请求
        (tmp_path / 'interrupt.json').write_text(json.dumps(
            {'pid': os.getpid(), 'ts': time.time() - 100}))

        result = s.speak('你好')

        assert result['ok'] is True
        assert not speaker.stopped.is_set()
        s.close()


class TestTimeoutEstimate:
    def test_timeout_grows_with_length(self):
        short = mcp_server.TtsService._timeout_for('短')
        long = mcp_server.TtsService._timeout_for('长' * 200)

        assert long > short
        assert short >= 30.0
