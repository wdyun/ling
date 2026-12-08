# -*- coding: utf-8 -*-
"""熔断与回退链测试。"""
from vas.asr import FallbackTranscriber
from vas.resilience import CircuitBreaker
from vas.tts import AudioClip, FallbackSynthesizer


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Broken:
    name = 'broken'
    supports_stream = False

    def __init__(self):
        self.calls = 0

    def synthesize(self, text):
        self.calls += 1
        raise RuntimeError('down')

    def warmup(self):
        raise RuntimeError('down')

    def health(self):
        return {'name': self.name}


class Good:
    name = 'good'
    supports_stream = False

    def __init__(self):
        self.calls = 0

    def synthesize(self, text):
        self.calls += 1
        return AudioClip(pcm=b'\x00\x00' * 100, sample_rate=24000)

    def warmup(self):
        pass

    def health(self):
        return {'name': self.name}


class HalfStream:
    name = 'half'
    supports_stream = True

    def __init__(self):
        self.calls = 0

    def synthesize(self, text):
        return AudioClip(pcm=b'\x00\x00' * 100, sample_rate=24000)

    def stream(self, text):
        self.calls += 1
        yield self.synthesize(text)
        raise RuntimeError('mid-stream failure')

    def health(self):
        return {'name': self.name}


class TestCircuitBreaker:
    def test_open_and_half_open(self):
        clk = Clock()
        br = CircuitBreaker('x', cooldown_sec=10, clock=clk)
        assert br.allow()
        br.failure('boom')
        assert not br.allow()
        clk.t = 9.9
        assert not br.allow()
        clk.t = 10.0
        assert br.allow()
        br.success()
        assert not br.is_open

    def test_state_contains_retry(self):
        clk = Clock()
        br = CircuitBreaker('x', cooldown_sec=5, clock=clk)
        br.failure('boom')
        st = br.state()
        assert st['open'] and st['retry_in_sec'] == 5.0


class EmptyASR:
    name = 'empty'
    def __init__(self):
        self.calls = 0
    def transcribe(self, path):
        self.calls += 1
        return ''
    def health(self):
        return {'name': self.name}


class GoodASR:
    name = 'good-asr'
    def transcribe(self, path):
        return '你好'
    def health(self):
        return {'name': self.name}


class TestASRFallback:
    def test_empty_result_does_not_open_breaker(self):
        empty, good = EmptyASR(), GoodASR()
        fb = FallbackTranscriber([empty, good], cooldown_sec=60)
        assert fb.transcribe('x') == '你好'
        assert empty.calls == 1
        # 第二次仍应尝试 empty（静音不是故障），然后回落 good
        assert fb.transcribe('x') == '你好'
        assert empty.calls == 2


class TestFallbackCaching:
    def test_broken_backend_skipped_after_first_failure(self):
        broken, good = Broken(), Good()
        fb = FallbackSynthesizer([broken, good], cooldown_sec=60)
        assert fb.synthesize('你好') is not None
        assert broken.calls == 1
        assert fb.synthesize('再见') is not None
        assert broken.calls == 1, '熔断打开后不应再请求坏后端'
        assert good.calls == 2

    def test_partial_stream_does_not_duplicate(self):
        half = HalfStream()
        good = Good()
        fb = FallbackSynthesizer([half, good], cooldown_sec=60)
        clips = list(fb.stream('你好'))
        assert len(clips) == 1
        assert half.calls == 1
        assert good.calls == 0, '已经播出半句后不能从头回退'
