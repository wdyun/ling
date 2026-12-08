# -*- coding: utf-8 -*-
"""miniaudio 跨平台音频后端的回归测试。

分三层：
  1. 后端选择 / 工厂：monkeypatch 探测函数，验证 resolve_backend / make_* 逻辑；
  2. 播放句柄协议：注入 fake miniaudio，验证 _PlaybackHandle 的
     poll/terminate/wait/returncode 与 subprocess.Popen 协议兼容（不打真设备）；
  3. 真实采集（无声）：用 Backend.NULL 虚拟设备跑 MiniaudioMic，验证取帧/排空；
     miniaudio 未安装时跳过。
另含子进程后端未被破坏的回归断言。
"""
from __future__ import annotations

import sys
import threading
import time
from unittest import mock

import pytest

import vas.audio.miniaudio_backend as mb
from vas.tts.base import AudioClip


# --------------------------------------------------------------------------
# 1. 后端选择 / 工厂
# --------------------------------------------------------------------------

def test_resolve_subprocess_forced():
    assert mb.resolve_backend('subprocess') == 'subprocess'


def test_resolve_miniaudio_falls_back_when_unavailable(monkeypatch):
    monkeypatch.setattr(mb, 'is_available', lambda: False)
    assert mb.resolve_backend('miniaudio') == 'subprocess'


def test_resolve_auto_linux_with_tools_stays_subprocess(monkeypatch):
    """回归安全：Linux 且子进程工具齐全时 auto 仍走子进程。"""
    monkeypatch.setattr(mb, 'is_available', lambda: True)
    monkeypatch.setattr(mb.sys, 'platform', 'linux')
    monkeypatch.setattr(mb, '_subprocess_tools_present', lambda: True)
    assert mb.resolve_backend('auto') == 'subprocess'


def test_resolve_auto_windows_uses_miniaudio(monkeypatch):
    monkeypatch.setattr(mb, 'is_available', lambda: True)
    monkeypatch.setattr(mb.sys, 'platform', 'win32')
    assert mb.resolve_backend('auto') == 'miniaudio'


def test_resolve_auto_no_miniaudio(monkeypatch):
    monkeypatch.setattr(mb, 'is_available', lambda: False)
    monkeypatch.setattr(mb.sys, 'platform', 'win32')
    assert mb.resolve_backend('auto') == 'subprocess'


def test_make_player_selects_class(monkeypatch):
    from vas.audio.player import AudioPlayer
    monkeypatch.setattr(mb, 'resolve_backend', lambda n='auto': 'subprocess')
    assert isinstance(mb.make_player('auto'), AudioPlayer)
    monkeypatch.setattr(mb, 'resolve_backend', lambda n='auto': 'miniaudio')
    assert isinstance(mb.make_player('auto'), mb.MiniaudioPlayer)


def test_make_mic_selects_class(monkeypatch):
    from vas.audio.recorder import MicrophoneStream
    monkeypatch.setattr(mb, 'resolve_backend', lambda n='auto': 'subprocess')
    assert isinstance(mb.make_mic('auto'), MicrophoneStream)
    monkeypatch.setattr(mb, 'resolve_backend', lambda n='auto': 'miniaudio')
    assert isinstance(mb.make_mic('auto'), mb.MiniaudioMic)


# --------------------------------------------------------------------------
# 2. 播放句柄协议（fake miniaudio，不打真设备）
# --------------------------------------------------------------------------

class _FakePlaybackDevice:
    """模拟 miniaudio.PlaybackDevice：后台线程消费生成器直至耗尽。"""

    def __init__(self, **kw):
        self.kw = kw
        self.running = False
        self._g = None

    def start(self, g):
        self._g = g
        self.running = True
        fc = max(1, int(self.kw.get('sample_rate', 24000) // 50))

        def pump():
            try:
                while True:
                    if self._g.send(fc) is None:
                        break
            except StopIteration:
                pass
            except Exception:  # noqa: BLE001
                pass
            self.running = False

        threading.Thread(target=pump, daemon=True).start()

    def stop(self):
        self.running = False

    def close(self):
        self.running = False


def _s16_clip(seconds: float = 0.2, rate: int = 24000) -> AudioClip:
    n = int(rate * seconds)
    return AudioClip(pcm=b'\x00\x00' * n, sample_rate=rate, channels=1,
                     sample_width=2)


def test_playback_handle_completes_and_reports_zero():
    fake = mock.MagicMock()
    fake.PlaybackDevice = _FakePlaybackDevice
    fake.SampleFormat.SIGNED16 = 2
    fake.SampleFormat.FLOAT32 = 3
    with mock.patch.dict(sys.modules, {'miniaudio': fake}):
        player = mb.MiniaudioPlayer()
        h = player.spawn(_s16_clip(0.2))
        assert h is not None
        rc = h.wait(timeout=5)
        assert rc == 0
        assert h.poll() == 0


def test_playback_handle_terminate():
    fake = mock.MagicMock()
    fake.PlaybackDevice = _FakePlaybackDevice
    fake.SampleFormat.SIGNED16 = 2
    fake.SampleFormat.FLOAT32 = 3
    with mock.patch.dict(sys.modules, {'miniaudio': fake}):
        player = mb.MiniaudioPlayer()
        h = player.spawn(_s16_clip(2.0))   # 较长，保证 terminate 时还在播
        time.sleep(0.05)
        h.terminate()
        assert h.wait(timeout=5) is not None
        assert h.poll() is not None


def test_player_play_stream_blocks_per_clip():
    fake = mock.MagicMock()
    fake.PlaybackDevice = _FakePlaybackDevice
    fake.SampleFormat.SIGNED16 = 2
    fake.SampleFormat.FLOAT32 = 3
    with mock.patch.dict(sys.modules, {'miniaudio': fake}):
        player = mb.MiniaudioPlayer()
        ok = player.play_stream(iter([_s16_clip(0.05), _s16_clip(0.05)]))
        assert ok is True


# --------------------------------------------------------------------------
# 3. 真实采集（Backend.NULL 虚拟设备，无声）
# --------------------------------------------------------------------------

@pytest.mark.skipif(not mb.is_available(), reason='miniaudio 未安装')
def test_mic_null_backend_frames():
    import miniaudio as ma
    mic = mb.MiniaudioMic(sample_rate=16000, frame_ms=30,
                          backends=[ma.Backend.NULL], stall_timeout=1.0)
    mic.start()
    try:
        frame = mic.read_frame()
        assert frame is not None
        assert len(frame) == mic.frame_bytes
        assert isinstance(frame, bytes)
        # NULL 采集为静音
        assert mb.frame_rms(frame) == 0.0
    finally:
        mic.stop()


@pytest.mark.skipif(not mb.is_available(), reason='miniaudio 未安装')
def test_mic_drain_and_level_history():
    import miniaudio as ma
    mic = mb.MiniaudioMic(sample_rate=16000, frame_ms=30,
                          backends=[ma.Backend.NULL], stall_timeout=1.0)
    mic.start()
    try:
        time.sleep(0.1)
        dropped = mic.drain()
        assert dropped >= 0
        assert isinstance(mic.level_history(), list)
    finally:
        mic.stop()


# --------------------------------------------------------------------------
# 回归：子进程后端与 StreamingSpeaker 默认路径未被破坏
# --------------------------------------------------------------------------

def test_subprocess_classes_intact():
    from vas.audio.player import AudioPlayer
    from vas.audio.recorder import MicrophoneStream
    assert hasattr(AudioPlayer, 'play') and hasattr(AudioPlayer, 'play_stream')
    assert hasattr(MicrophoneStream, 'frames')
    assert hasattr(MicrophoneStream, 'read_frame')


def test_streaming_speaker_player_kwarg():
    from vas.pipeline import StreamingSpeaker

    class DummySynth:
        supports_stream = False
        max_parallel = 1

        def stream(self, text):  # pragma: no cover - 不会被调用
            return iter(())

    sp = StreamingSpeaker(DummySynth(), 'pw-play', player=None)
    assert sp.player is None
    marker = object()
    sp2 = StreamingSpeaker(DummySynth(), 'pw-play', player=marker)
    assert sp2.player is marker