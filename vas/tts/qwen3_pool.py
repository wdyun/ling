# -*- coding: utf-8 -*-
"""多卡 Qwen3-TTS 池：按段轮询多个 worker，支持并发合成。"""
from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

from ..resilience import CircuitBreaker
from .base import AudioClip, Synthesizer
from .qwen3 import Qwen3HTTP


class Qwen3Pool(Synthesizer):
    """多个 Qwen3 HTTP worker 的轮询池。

    StreamingSpeaker 的多个合成线程会同时调用 synthesize()，这里用锁做
    轮询分配，保证两个请求尽量落到不同 GPU worker 上。
    """

    name = 'qwen3-pool'
    supports_stream = False

    def __init__(self, urls: list[str], timeout: float = 30.0,
                 ref_audio: str = '', ref_text: str = '',
                 cooldown_sec: float = 30.0):
        urls = [u.strip().rstrip('/') for u in urls if u and u.strip()]
        if not urls:
            raise ValueError('至少需要一个 Qwen3 worker URL')
        self.workers = [
            Qwen3HTTP(u, timeout=timeout, ref_audio=ref_audio,
                      ref_text=ref_text)
            for u in urls
        ]
        self._breakers = [
            CircuitBreaker(name='qwen3-%d' % i, cooldown_sec=cooldown_sec)
            for i in range(len(self.workers))
        ]
        self._rr = 0
        self._lock = threading.Lock()
        # 给 StreamingSpeaker 用：有几张卡就开几个合成线程
        self.max_parallel = len(self.workers)

    def _next_indices(self) -> list[int]:
        with self._lock:
            start = self._rr
            self._rr = (self._rr + 1) % len(self.workers)
        return [(start + i) % len(self.workers)
                for i in range(len(self.workers))]

    def synthesize(self, text: str, ref_audio: str = '',
                   ref_text: str = '') -> AudioClip | None:
        for idx in self._next_indices():
            br = self._breakers[idx]
            if not br.allow():
                continue
            try:
                clip = self.workers[idx].synthesize(
                    text, ref_audio=ref_audio, ref_text=ref_text)
            except Exception as e:  # noqa: BLE001
                br.failure(str(e))
                sys.stderr.write('[tts %s 失败] %s\n'
                                 % (self.workers[idx].name, str(e)[:100]))
                continue
            if clip is not None:
                br.success()
                return clip
            br.failure('返回空音频')
        return None

    def stream(self, text: str) -> Iterator[AudioClip]:
        clip = self.synthesize(text)
        if clip is not None:
            yield clip

    def _warm_one(self, idx: int) -> bool:
        try:
            self.workers[idx].warmup()
            self._breakers[idx].success()
            return True
        except Exception as e:  # noqa: BLE001
            self._breakers[idx].failure(str(e))
            sys.stderr.write('[tts %s 预热失败] %s\n'
                             % (self.workers[idx].name, str(e)[:120]))
            return False

    def warmup(self) -> None:
        # 并行等两张卡：避免一张卡慢导致另一张也迟迟不开始服务
        with ThreadPoolExecutor(max_workers=len(self.workers)) as ex:
            results = list(ex.map(self._warm_one, range(len(self.workers))))
        if not any(results):
            raise RuntimeError('所有 Qwen3 worker 预热失败')

    def close(self) -> None:
        for w in self.workers:
            try:
                w.close()
            except Exception:  # noqa: BLE001
                pass

    def health(self) -> dict:
        return {
            'backend': self.name,
            'max_parallel': self.max_parallel,
            'workers': [w.health() for w in self.workers],
            'breakers': [b.state() for b in self._breakers],
        }
