# -*- coding: utf-8 -*-
"""SenseVoice 适配器：阿里 FunASR 的 SenseVoiceSmall，中文准且快。

本地模型，~0.2s/句，适合实时语音对话。失败时调用方应回退 Whisper。
"""
from __future__ import annotations

import os
import re
import sys

from .base import Transcriber

_SV_TAG_RE = re.compile(r'<\|[^|]*\|>')


class SenseVoice(Transcriber):
    """SenseVoiceSmall（FunASR）。"""

    name = 'sensevoice'

    def __init__(self, model_dir: str, language: str = 'zh',
                 device: str = 'cpu'):
        self.model_dir = os.path.expanduser(model_dir)
        self.language = language
        self.device = device or 'cpu'
        self._model = None

    def _load(self):
        """懒加载模型。"""
        if self._model is not None:
            return
        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError('未找到 SenseVoice 模型目录: %s' % self.model_dir)
        from funasr import AutoModel
        print('[sensevoice] 加载模型（device=%s）…' % self.device, file=sys.stderr)
        try:
            self._model = AutoModel(
                model=self.model_dir, disable_update=True,
                device=self.device, disable_pbar=True)
        except Exception as e:  # noqa: BLE001
            # GPU 初始化失败（驱动/显存）时不让整个助手起不来
            if self.device != 'cpu':
                sys.stderr.write('[sensevoice] %s 加载失败，回退 CPU: %s\n'
                                 % (self.device, str(e)[:120]))
                self.device = 'cpu'
                self._model = AutoModel(
                    model=self.model_dir, disable_update=True,
                    device='cpu', disable_pbar=True)
            else:
                raise
        print('[sensevoice] 模型就绪', file=sys.stderr)

    def transcribe(self, audio_path: str) -> str:
        """转写音频文件。"""
        if not os.path.isfile(audio_path):
            return ''
        self._load()
        try:
            res = self._model.generate(input=audio_path, language=self.language, use_itn=True)
            text = res[0]['text'] if res else ''
            return _SV_TAG_RE.sub('', text).strip()
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[sensevoice 转写失败] %s\n' % str(e)[:120])
            return ''

    def warmup(self) -> None:
        self._load()

    def health(self) -> dict:
        return {
            'backend': self.name,
            'model_dir': self.model_dir,
            'device': self.device,
            'loaded': self._model is not None,
            'exists': os.path.isdir(self.model_dir),
        }