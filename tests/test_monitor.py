# -*- coding: utf-8 -*-
"""监控功能测试：麦克风音量采样、系统采样器、/api/monitor 端点。

不启动录音进程、不依赖 nvidia-smi 是否可用。
"""
import array
import json
import math
import os
import urllib.request

import pytest

from vas.audio.recorder import MicrophoneStream
from vas.hardware import SystemSampler


def _pcm(amplitude: int, samples: int = 480) -> bytes:
    a = array.array('h', [amplitude] * samples)
    return a.tobytes()


class TestMicLevel:
    def test_rms_scales_with_amplitude(self):
        mic = MicrophoneStream(sample_rate=16000, device='default')
        mic._track_level(_pcm(0))
        assert mic.last_rms == 0.0
        mic._track_level(_pcm(16384))     # 半幅 → ≈0.5
        assert 0.45 < mic.last_rms < 0.55

    def test_level_history_keeps_recent(self):
        mic = MicrophoneStream(sample_rate=16000, device='default')
        for _ in range(5):
            mic._track_level(_pcm(3277))
        hist = mic.level_history(30.0)
        assert len(hist) == 5
        assert all(isinstance(p, list) and len(p) == 2 for p in hist)
        # 时间窗口外的样本被过滤
        assert mic.level_history(0.0) == []

    def test_garbage_frame_tolerated(self):
        mic = MicrophoneStream(sample_rate=16000, device='default')
        mic._track_level(b'\x01')            # 单字节，凑不成采样点
        mic._track_level(b'')                 # 空帧
        assert mic.last_rms == 0.0
        mic._track_level(b'\x00\x00\x00')    # 奇数字节：截成完整 2 字节
        assert mic.last_rms == 0.0


class TestSystemSampler:
    def test_cpu_needs_two_samples(self):
        s = SystemSampler()
        first = s._cpu_pct()
        second = s._cpu_pct()
        assert first == 0.0
        assert 0.0 <= second <= 100.0

    def test_cpu_ticks_available(self):
        from vas.hardware import _cpu_ticks
        ticks = _cpu_ticks()          # Linux /proc/stat，macOS host_statistics
        assert ticks is not None
        total, idle = ticks
        assert total >= idle >= 0

    def test_mem_plausible(self):
        info = SystemSampler()._mem()
        assert info['total_mb'] > 0
        assert 0 <= info['used_mb'] <= info['total_mb']
        assert 0 <= info['pct'] <= 100

    def test_sample_shape(self):
        data = SystemSampler(gpu_interval=0.0).sample()
        assert set(data) == {'cpu_pct', 'mem', 'gpus'}
        assert isinstance(data['gpus'], list)

    def test_gpu_failure_keeps_previous(self, monkeypatch):
        s = SystemSampler(gpu_interval=0.0)
        s._last_gpus = [{'index': 0, 'name': 'fake', 'util_pct': 1.0,
                         'used_mb': 1, 'total_mb': 2}]
        monkeypatch.setattr('vas.hardware.shutil.which',
                            lambda _: '/usr/bin/nvidia-smi')

        def boom(*a, **kw):
            raise OSError('no gpu')
        monkeypatch.setattr('vas.hardware.subprocess.run', boom)
        assert s._gpus() == s._last_gpus    # 失败不清空旧值


class TestMonitorEndpoint:
    def test_monitor_json(self, tmp_path, monkeypatch):
        from vas import config_store
        from vas.config import Config
        from vas.state import RuntimeState
        from vas.webui import WebUI

        monkeypatch.setattr(config_store, 'CONFIG_PATH',
                            str(tmp_path / 'config.json'))
        cfg = Config.load()
        state = RuntimeState(path='')
        state.record_turn(user='你好', assistant='在',
                          timings={'asr_ms': 100.0, 'llm_first_ms': 200.0,
                                   'total_ms': 900.0})
        ui = WebUI(cfg, port=0, state=state)
        ui.start()
        try:
            with urllib.request.urlopen(
                    'http://127.0.0.1:%d/api/monitor' % ui.port,
                    timeout=5) as r:
                data = json.loads(r.read())
        finally:
            ui.stop()
        assert 'system' in data and 'mic_levels' in data
        assert data['mic_rms'] == 0.0          # 没有麦克风时为 0
        assert data['turns'][0]['timings']['asr_ms'] == 100.0

    def test_monitor_with_fake_mic(self, tmp_path, monkeypatch):
        from vas import config_store
        from vas.config import Config
        from vas.state import RuntimeState
        from vas.webui import WebUI

        monkeypatch.setattr(config_store, 'CONFIG_PATH',
                            str(tmp_path / 'config.json'))
        cfg = Config.load()
        mic = MicrophoneStream(sample_rate=16000, device='default')
        mic._track_level(_pcm(3277))
        ui = WebUI(cfg, port=0, state=RuntimeState(path=''), mic=mic)
        ui.start()
        try:
            with urllib.request.urlopen(
                    'http://127.0.0.1:%d/api/monitor' % ui.port,
                    timeout=5) as r:
                data = json.loads(r.read())
        finally:
            ui.stop()
        assert 0.05 < data['mic_rms'] < 0.15
        assert len(data['mic_levels']) == 1