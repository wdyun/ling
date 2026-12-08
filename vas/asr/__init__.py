# -*- coding: utf-8 -*-
"""ASR 模块：策略模式 + 适配器。

导出：
  Transcriber           抽象接口（所有后端实现这个）
  FallbackTranscriber   多后端回退链
  SenseVoice            SenseVoiceSmall（FunASR，中文准且快）
  Whisper               faster-whisper（回退）

用法：
  from vas.asr import FallbackTranscriber, SenseVoice, Whisper

  asr = FallbackTranscriber([
      SenseVoice('~/models/models/iic--SenseVoiceSmall/snapshots/master'),
      Whisper('small'),
  ])
  text = asr.transcribe('audio.wav')
"""
from .base import Transcriber, FallbackTranscriber
from .sensevoice import SenseVoice
from .whisper import Whisper

__all__ = [
    'Transcriber',
    'FallbackTranscriber',
    'SenseVoice',
    'Whisper',
]