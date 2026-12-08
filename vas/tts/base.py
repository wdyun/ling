# -*- coding: utf-8 -*-
"""TTS 抽象接口。

策略模式：上层（播放器）只依赖 Synthesizer，不关心背后是 CosyVoice、
edge-tts 还是任何第三方服务。新后端只要实现这个接口即可接入。

两种合成形态：
  synthesize(text) -> AudioClip        整段合成，简单但首字节延迟高
  stream(text)     -> Iterator[AudioClip]  流式，首块延迟低（CosyVoice 原生支持）

播放器优先用 stream()；后端不支持时回退到 synthesize() 的单元素迭代器。
"""
from __future__ import annotations

import abc
import threading
from dataclasses import dataclass
from typing import Iterator

from ..resilience import CircuitBreaker


@dataclass
class AudioClip:
    """一段音频。pcm 为原始字节，sample_rate/channels/sample_width 描述格式。

    path 非空时表示音频已落盘（HTTP 后端常见），播放器可直接交给外部播放命令。
    """
    pcm: bytes = b''
    sample_rate: int = 24000
    channels: int = 1
    sample_width: int = 2      # 字节数，2=16bit
    path: str | None = None    # 已落盘文件路径（播放器用完负责删除）

    @property
    def duration(self) -> float:
        """音频时长（秒）。"""
        if not self.pcm:
            return 0.0
        n = len(self.pcm) / (self.channels * self.sample_width)
        return n / self.sample_rate if self.sample_rate else 0.0

    def cleanup(self) -> None:
        """删除落盘文件（若有）。"""
        import os
        if self.path:
            try:
                os.unlink(self.path)
            except OSError:
                pass


class Synthesizer(abc.ABC):
    """TTS 后端接口。所有实现必须无状态可重入（除内部锁外）。"""

    #: 后端名称，用于日志与选择
    name: str = 'abstract'

    #: 是否原生支持流式；False 时 stream() 应退化为整段合成
    supports_stream: bool = False
    #: 可并行合成数（多卡 worker 池 > 1）
    max_parallel: int = 1

    @abc.abstractmethod
    def synthesize(self, text: str) -> AudioClip | None:
        """整段合成。失败返回 None（调用方负责回退）。"""
        raise NotImplementedError

    def stream(self, text: str) -> Iterator[AudioClip]:
        """流式合成，逐块 yield。默认实现：整段合成后包成单元素迭代器。"""
        clip = self.synthesize(text)
        if clip is not None:
            yield clip
        return

    def warmup(self) -> None:
        """可选预热（加载模型等）。默认空实现。"""

    def close(self) -> None:
        """可选释放资源。默认空实现。"""

    def health(self) -> dict:
        """健康信息，用于诊断。默认返回名称。"""
        return {'backend': self.name}


class FallbackSynthesizer(Synthesizer):
    """按顺序尝试多个后端，第一个成功即用。

    每个后端带一个熔断器：失败后短时间直接跳过，避免本地服务挂掉时
    每一段都吃一次超时。例：Qwen3 服务没启动 → 第一次失败后 30 秒内
    直接走 CosyVoice / EdgeTTS。
    """

    name = 'fallback'

    def __init__(self, backends: list[Synthesizer],
                 cooldown_sec: float = 30.0):
        if not backends:
            raise ValueError('至少需要一个后端')
        self.backends = backends
        self.supports_stream = any(b.supports_stream for b in backends)
        self._active: Synthesizer | None = None
        self._breakers = [
            (b, CircuitBreaker(name=b.name, cooldown_sec=cooldown_sec))
            for b in backends
        ]
        self._breaker_lock = threading.Lock()
        self.max_parallel = max(
            (getattr(b, 'max_parallel', 1) for b in backends), default=1)

    def _try(self, text: str, skip: set[int] | None = None):
        import sys
        skip = skip or set()
        for b, br in self._breakers:
            if id(b) in skip or not br.allow():
                continue
            try:
                clip = b.synthesize(text)
            except Exception as e:  # noqa: BLE001
                br.failure(str(e))
                sys.stderr.write('[tts %s 失败] %s\n' % (b.name, str(e)[:120]))
                continue
            if clip is not None:
                br.success()
                self._active = b
                return clip
            br.failure('返回空音频')
        return None

    def synthesize(self, text: str) -> AudioClip | None:
        return self._try(text)

    def stream(self, text: str):
        """优先流式后端；流式失败且尚未出音频时才回退整段。

        如果已经 yield 过音频再抛异常，不能从头重试，否则用户会听到
        重复的半句话。
        """
        import sys
        tried: set[int] = set()
        for b, br in self._breakers:
            if not b.supports_stream or not br.allow():
                continue
            tried.add(id(b))
            got = False
            try:
                for clip in b.stream(text):
                    got = True
                    br.success()
                    self._active = b
                    yield clip
                if got:
                    return
                br.failure('流式返回空音频')
            except Exception as e:  # noqa: BLE001
                br.failure(str(e))
                sys.stderr.write('[tts %s 流式失败] %s\n'
                                 % (b.name, str(e)[:120]))
                if got:
                    return
        clip = self._try(text, skip=tried)
        if clip is not None:
            yield clip

    def warmup(self) -> None:
        import sys
        for b, br in self._breakers:
            try:
                b.warmup()
                br.success()
            except Exception as e:  # noqa: BLE001
                br.failure(str(e))
                sys.stderr.write('[tts %s 预热失败] %s\n'
                                 % (b.name, str(e)[:120]))

    def close(self) -> None:
        for b in self.backends:
            try:
                b.close()
            except Exception:  # noqa: BLE001
                pass

    def health(self) -> dict:
        return {
            'backend': self.name,
            'active': self._active.name if self._active else None,
            'backends': [b.health() for b in self.backends],
            'breakers': [br.state() for _, br in self._breakers],
        }