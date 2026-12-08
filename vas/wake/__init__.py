# -*- coding: utf-8 -*-
"""唤醒词检测模块：策略模式 + 适配器。

导出：
  WakeDetector      抽象接口（所有后端实现这个）
  WakeMatcher       文本层面唤醒词匹配（模糊变体、拼音容错）
  SherpaKWS         sherpa-onnx KWS 模型适配器（快，专门听唤醒词）

用法：
  from vas.wake import SherpaKWS, WakeMatcher

  # KWS 模型（推荐）
  kws = SherpaKWS('~/models/sherpa-kws/...', ['贾维斯', '小迪'])
  kws.warmup()
  for frame in mic.frames():
      if kws.detect(frame):
          # 唤醒成功
          ...

  # VAD+ASR 回退（文本匹配）
  matcher = WakeMatcher(['贾维斯', '小迪'])
  text = asr.transcribe(audio_path)
  if matcher.match(text):
      rest = matcher.strip_wake(text)
      # 唤醒成功，rest 是后续指令（可能为空）
"""
from .base import WakeDetector, WakeMatcher
from .kws import SherpaKWS

__all__ = [
    'WakeDetector',
    'WakeMatcher',
    'SherpaKWS',
]