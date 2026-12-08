# -*- coding: utf-8 -*-
"""Whisper 适配器：faster-whisper，作为 SenseVoice 的回退。

本地模型，精度稍低但兼容性好；失败时返回空串。
"""
from __future__ import annotations

import os
import sys

from .base import Transcriber


class Whisper(Transcriber):
    """faster-whisper（CTranslate2 加速版）。"""

    name = 'whisper'

    def __init__(self, model: str = 'small', language: str = 'zh'):
        self.model_spec = os.path.expanduser(model)
        self.language = language
        self._model = None

    def _load(self):
        """懒加载模型。"""
        if self._model is not None:
            return
        from faster_whisper import WhisperModel
        print('[whisper] 加载模型 %s …' % self.model_spec, file=sys.stderr)
        try:
            self._model = WhisperModel(
                self.model_spec, device='cpu', compute_type='int8')
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[whisper] 加载失败，回退 small: %s\n' % str(e)[:120])
            self._model = WhisperModel('small', device='cpu', compute_type='int8')
        print('[whisper] 模型就绪', file=sys.stderr)

    def transcribe(self, audio_path: str) -> str:
        """转写音频文件。"""
        if not os.path.isfile(audio_path):
            return ''
        self._load()
        try:
            import wave
            import numpy as np
            with wave.open(audio_path) as w:
                frames = w.readframes(w.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            segments, info = self._model.transcribe(
                audio, language=self.language, vad_filter=True, beam_size=5)
            return ''.join(s.text for s in segments).strip()
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[whisper 转写失败] %s\n' % str(e)[:120])
            return ''

    def warmup(self) -> None:
        self._load()

    def health(self) -> dict:
        return {
            'backend': self.name,
            'model_spec': self.model_spec,
            'loaded': self._model is not None,
        }