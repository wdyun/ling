# -*- coding: utf-8 -*-
"""硬件探测与自动调参测试（不依赖真实 GPU）。"""
import os

from vas.hardware import GPUInfo, HardwareProfile, recommend, apply_autotune


def _profile(free: int, cores: int = 8, avail: int = 16000) -> HardwareProfile:
    return HardwareProfile(
        cpu_cores=cores, ram_total_mb=32000, ram_available_mb=avail,
        gpus=[GPUInfo('TestGPU', 24000, free, 24000 - free)] if free else [],
    )


class TestRecommend:
    def test_high_vram(self):
        t = recommend(_profile(8000, cores=12))
        assert t.asr_device == 'cuda'
        assert t.prefetch == 3
        assert t.seg_chars == 18

    def test_mid_vram(self):
        t = recommend(_profile(4000, cores=8))
        assert t.asr_device == 'cuda'
        assert t.prefetch == 2

    def test_low_vram(self):
        t = recommend(_profile(800, cores=4))
        assert t.asr_device == 'cpu'
        assert t.prefetch == 1
        assert t.seg_chars == 12

    def test_no_gpu(self):
        t = recommend(_profile(0, cores=4))
        assert t.asr_device == 'cpu'
        assert t.prefetch == 1
        assert t.frame_ms == 30

    def test_low_ram_tightens_prefetch(self):
        t = recommend(_profile(8000, cores=12, avail=800))
        assert t.prefetch == 1
        assert '内存' in t.reason

    def test_priority_passthrough(self):
        t = recommend(_profile(8000), priority='quality')
        assert t.tts_priority == 'quality'

    def test_multi_gpu_picks_most_free(self):
        hw = HardwareProfile(
            cpu_cores=12, ram_total_mb=32000, ram_available_mb=16000,
            gpus=[GPUInfo('a', 24000, 2000, 22000),
                  GPUInfo('b', 24000, 9000, 15000)])
        assert recommend(hw).asr_device == 'cuda:1'


class TestApplyAutotune:
    def test_sets_fields_when_not_explicit(self, monkeypatch):
        from vas.config import Config

        for key in ('SEG_CHARS', 'PREFETCH', 'TTS_MAX_Q', 'FRAME_MS',
                    'ASR_DEVICE', 'TTS_PRIORITY'):
            monkeypatch.delenv('VAS_' + key, raising=False)
            monkeypatch.delenv('VOICE_' + key, raising=False)
        cfg = Config()
        tuning = apply_autotune(cfg, _profile(8000), recommend(_profile(8000)))
        assert cfg.seg.seg_chars == tuning.seg_chars
        assert cfg.tts.max_q == tuning.max_q
        assert cfg.asr.device == 'cuda'

    def test_explicit_env_wins(self, monkeypatch):
        from vas.config import Config

        monkeypatch.setenv('VAS_SEG_CHARS', '42')
        monkeypatch.setenv('VAS_ASR_DEVICE', 'cpu')
        cfg = Config()
        apply_autotune(cfg, _profile(8000), recommend(_profile(8000)))
        assert cfg.seg.seg_chars == 42
        assert cfg.asr.device == 'cpu'

    def test_profile_summary(self):
        assert 'CPU 8 核' in _profile(8000).summary()
        assert 'TestGPU' in _profile(8000).summary()
