# -*- coding: utf-8 -*-
"""多卡 TTS worker 池测试（不访问真实 GPU 服务）。"""
import threading
import time

from vas.tts import AudioClip, Qwen3Pool


class FakeQwen:
    """替身 Qwen3HTTP：记录调用的 worker 索引。"""

    counter = 0
    lock = threading.Lock()

    def __init__(self, url, timeout=30.0, ref_audio='', ref_text=''):
        with FakeQwen.lock:
            FakeQwen.counter += 1
            self.index = FakeQwen.counter - 1
        self.url = url
        self.fail = False
        self.calls = 0
        self.call_lock = threading.Lock()

    @property
    def name(self):
        return 'fake-qwen-%d' % self.index

    def synthesize(self, text, ref_audio='', ref_text=''):
        with self.call_lock:
            self.calls += 1
        time.sleep(0.02)
        if self.fail:
            raise RuntimeError('worker down')
        return AudioClip(pcm=b'\x00\x00' * 100, sample_rate=24000)

    def stream(self, text):
        return iter([self.synthesize(text)])

    def warmup(self):
        if self.fail:
            raise RuntimeError('worker down')

    def health(self):
        return {'backend': self.name, 'online': not self.fail}

    def close(self):
        pass


class TestQwen3Pool:
    def setup_method(self):
        FakeQwen.counter = 0

    def test_round_robin_and_parallelism(self, monkeypatch):
        monkeypatch.setattr('vas.tts.qwen3_pool.Qwen3HTTP', FakeQwen)
        from vas.tts.qwen3_pool import Qwen3Pool as Pool
        pool = Pool(['http://a', 'http://b'])
        assert pool.max_parallel == 2
        results = []
        lock = threading.Lock()

        def one():
            clip = pool.synthesize('你好')
            with lock:
                results.append(clip is not None)

        threads = [threading.Thread(target=one) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(results)
        calls = sorted(w.calls for w in pool.workers)
        assert calls == [2, 2], '请求应均匀分配到两个 worker'

    def test_failed_worker_falls_back(self, monkeypatch):
        monkeypatch.setattr('vas.tts.qwen3_pool.Qwen3HTTP', FakeQwen)
        from vas.tts.qwen3_pool import Qwen3Pool as Pool
        pool = Pool(['http://a', 'http://b'])
        pool.workers[0].fail = True
        for _ in range(4):
            assert pool.synthesize('你好') is not None
        assert pool.workers[0].calls == 1, '失败 worker 熔断后不应反复请求'
        assert pool.workers[1].calls == 4


class TestFactoryPool:
    def test_multiple_urls_build_pool(self, monkeypatch, tmp_path):
        from vas.config import Config
        from vas.tts import build_synthesizer
        cfg = Config()
        cfg.tts.backend = 'auto'  # 默认已是 edge，这里显式测 auto 顺序推导
        cfg.tts.qwen3_urls = ['http://a', 'http://b']
        cfg.tts.qwen3_url = 'http://a'
        cfg.runtime.tts_order = ['qwen3', 'edge']
        synth = build_synthesizer(cfg)
        assert synth.backends[0].name == 'qwen3-pool'
        assert synth.max_parallel == 2
