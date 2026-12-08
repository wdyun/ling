# -*- coding: utf-8 -*-
"""TTS 模块：策略模式 + 适配器。

导出：
  Synthesizer          抽象接口（所有后端实现这个）
  AudioClip            音频数据容器
  FallbackSynthesizer  多后端回退链
  CosyVoiceHTTP        本地 CosyVoice HTTP 服务适配器
  CosyVoiceLocal       进程内 CosyVoice 模型（支持原生流式）
  EdgeTTS              edge-tts 云端适配器

用法：
  from vas.tts import FallbackSynthesizer, CosyVoiceHTTP, EdgeTTS

  synth = FallbackSynthesizer([
      CosyVoiceHTTP('http://127.0.0.1:5288'),
      EdgeTTS(),
  ])
  clip = synth.synthesize('你好')
"""
from .base import Synthesizer, AudioClip, FallbackSynthesizer
from .cosyvoice import CosyVoiceHTTP, CosyVoiceLocal
from .edge import EdgeTTS
from .factory import build_synthesizer
from .qwen3 import Qwen3HTTP
from .qwen3_pool import Qwen3Pool

__all__ = [
    'Synthesizer',
    'AudioClip',
    'FallbackSynthesizer',
    'CosyVoiceHTTP',
    'CosyVoiceLocal',
    'EdgeTTS',
    'Qwen3HTTP',
    'Qwen3Pool',
    'build_synthesizer',
]