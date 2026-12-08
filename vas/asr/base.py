# -*- coding: utf-8 -*-
"""ASR 抽象接口。

策略模式：上层只依赖 Transcriber，不关心背后是 SenseVoice、Whisper 还是云端 API。
新后端只要实现 transcribe() 即可接入。
"""
from __future__ import annotations

import abc

from ..resilience import CircuitBreaker


class Transcriber(abc.ABC):
    """语音转文字接口。"""

    #: 后端名称，用于日志与选择
    name: str = 'abstract'

    @abc.abstractmethod
    def transcribe(self, audio_path: str) -> str:
        """转写音频文件（WAV/MP3 等），返回文本。失败返回空串。"""
        raise NotImplementedError

    def transcribe_bytes(self, pcm: bytes, sample_rate: int = 16000) -> str:
        """转写原始 PCM 字节（默认实现：落盘后调用 transcribe）。"""
        import os
        import tempfile
        import wave
        fd, path = tempfile.mkstemp(suffix='.wav', prefix='asr-')
        with os.fdopen(fd, 'wb') as f:
            with wave.open(f, 'wb') as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sample_rate)
                w.writeframes(pcm)
        try:
            return self.transcribe(path)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def warmup(self) -> None:
        """可选预热（加载模型等）。默认空实现。"""

    def health(self) -> dict:
        """健康信息。默认返回名称。"""
        return {'backend': self.name}


class FallbackTranscriber(Transcriber):
    """按顺序尝试多个后端，第一个成功即用。

    例：FallbackTranscriber([SenseVoice(), Whisper()])
    SenseVoice 挂了自动切 Whisper。
    """

    name = 'fallback'

    def __init__(self, backends: list[Transcriber],
                 cooldown_sec: float = 60.0):
        if not backends:
            raise ValueError('至少需要一个后端')
        self.backends = backends
        self._active: Transcriber | None = None
        self._breakers = [
            (b, CircuitBreaker(name=b.name, cooldown_sec=cooldown_sec))
            for b in backends
        ]

    def _try(self, path: str) -> str:
        import sys
        for b, br in self._breakers:
            if not br.allow():
                continue
            try:
                txt = b.transcribe(path)
            except Exception as e:  # noqa: BLE001
                br.failure(str(e))
                sys.stderr.write('[asr %s 失败] %s\n' % (b.name, str(e)[:120]))
                continue
            if txt.strip():
                br.success()
                self._active = b
                return txt
            # 空文本可能只是静音/噪声，不能据此熔断 ASR
        return ''

    def transcribe(self, audio_path: str) -> str:
        return self._try(audio_path)

    def warmup(self) -> None:
        for b, br in self._breakers:
            try:
                b.warmup()
                br.success()
            except Exception as e:  # noqa: BLE001
                br.failure(str(e))

    def health(self) -> dict:
        return {
            'backend': self.name,
            'active': self._active.name if self._active else None,
            'backends': [b.health() for b in self.backends],
            'breakers': [br.state() for _, br in self._breakers],
        }