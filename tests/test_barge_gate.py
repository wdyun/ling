# -*- coding: utf-8 -*-
"""打断灵敏度回归：音量门限工具、配置项、WebUI 往返。

背景：视频外放里的「停止/结束」曾误触发打断（KWS 阈值过低 + 无音量门限）。
"""
import array
import json
import math
import urllib.request

import pytest

from vas import config_store
from vas.audio.recorder import frame_rms, silence_if_quiet
from vas.config import Config, WakeConfig


def _tone_pcm(rms_target: float, n: int = 320) -> bytes:
    """生成指定 RMS（int16 刻度）的正弦帧。"""
    a = array.array('h')
    for i in range(n):
        # 正弦波 RMS = A / sqrt(2)
        a.append(int(rms_target * math.sqrt(2)
                     * math.sin(2 * math.pi * i / 32)))
    return a.tobytes()


class TestFrameRms:
    def test_known_amplitude(self):
        # 幅值 8000 的正弦 → RMS ≈ 8000/√2 ≈ 5657
        rms = frame_rms(_tone_pcm(5657.0))
        assert abs(rms - 5657.0) < 50

    def test_silence_is_zero(self):
        assert frame_rms(b'\x00\x00' * 320) == 0.0

    def test_empty_and_odd_frames(self):
        assert frame_rms(b'') == 0.0
        assert frame_rms(b'\x01') == 0.0   # 半个采样点，不崩

    def test_garbage_does_not_raise(self):
        assert frame_rms(b'\xff' * 101) >= 0.0


class TestSilenceIfQuiet:
    def test_quiet_frame_replaced_by_same_length_silence(self):
        quiet = _tone_pcm(200.0)          # 视频外放级别的音量
        out = silence_if_quiet(quiet, gate_rms=1500.0)
        assert out == b'\x00\x00' * (len(quiet) // 2)
        assert len(out) == len(quiet)

    def test_loud_frame_untouched(self):
        loud = _tone_pcm(8000.0)
        assert silence_if_quiet(loud, gate_rms=1500.0) == loud

    def test_at_gate_boundary_passes(self):
        tone = _tone_pcm(1500.0)
        assert silence_if_quiet(tone, gate_rms=frame_rms(tone)) == tone

    def test_zero_gate_never_gates(self):
        quiet = _tone_pcm(10.0)
        assert silence_if_quiet(quiet, gate_rms=0.0) == quiet


class TestWakeConfig:
    def test_default_barge_min_rms(self):
        assert WakeConfig().barge_min_rms == 1500.0

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv('VAS_BARGE_MIN_RMS', '3000')
        assert WakeConfig.from_env().barge_min_rms == 3000.0


@pytest.fixture
def ui(tmp_path, monkeypatch):
    from vas.state import RuntimeState
    from vas.webui import WebUI

    class FakeSynth:
        def health(self):
            return {'backend': 'fake', 'backends': []}

    monkeypatch.setattr(config_store, 'CONFIG_PATH',
                        str(tmp_path / 'config.json'))
    monkeypatch.setenv('VAS_AUTOTUNE', '0')
    cfg = Config.load()
    w = WebUI(cfg, port=0, state=RuntimeState(path=''), synth=FakeSynth(),
              preload_report=[])
    w.start()
    yield w
    w.stop()


class TestWebUISurface:
    def test_config_exposes_barge_min_rms(self, ui):
        with urllib.request.urlopen(
                'http://127.0.0.1:%d/api/config' % ui.port,
                timeout=5) as r:
            data = json.loads(r.read())
        assert data['wake']['barge_min_rms'] == 1500.0

    def test_barge_min_rms_roundtrip(self, ui, tmp_path):
        req = urllib.request.Request(
            'http://127.0.0.1:%d/api/config' % ui.port,
            data=json.dumps({'patch': {'wake': {'barge_min_rms': 2500.0}}})
            .encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=5) as r:
            assert json.loads(r.read())['ok']
        saved = json.loads((tmp_path / 'config.json').read_text(
            encoding='utf-8'))
        assert saved['wake']['barge_min_rms'] == 2500.0
        with urllib.request.urlopen(
                'http://127.0.0.1:%d/api/config' % ui.port,
                timeout=5) as r:
            data = json.loads(r.read())
        assert data['wake']['barge_min_rms'] == 2500.0

    def test_settings_page_has_gate_input(self, ui):
        # 打断门限的唯一入口是监控页粉线（可拖、热生效）；
        # 设置页只留指引提示，不再放输入框（避免两处入口不一致）
        with urllib.request.urlopen(
                'http://127.0.0.1:%d/' % ui.port, timeout=5) as r:
            html = r.read().decode('utf-8')
        assert 'wake_barge_rms' not in html          # 旧输入框已删
        assert "/api/barge_gate" in html             # 监控页拖线接口仍在
        assert '打断音量门槛在' in html               # 设置页指引提示