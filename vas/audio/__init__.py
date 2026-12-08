# -*- coding: utf-8 -*-
"""音频模块：录音、播放、VAD。

导出：
  MicrophoneStream     麦克风流式录音（持续 yield 帧）
  record_to_file       阻塞式录音（录完返回 WAV 路径）
  find_usb_mic         自动探测 USB 麦克风设备
  AudioPlayer          外部播放器封装（pw-play / aplay）
  VAD                  webrtcvad + RMS 双保险语音检测
  UtteranceBuffer      VAD 切句缓冲区

用法：
  from vas.audio import MicrophoneStream, AudioPlayer, VAD, UtteranceBuffer

  mic = MicrophoneStream(sample_rate=16000)
  vad = VAD(sample_rate=16000)
  buf = UtteranceBuffer(silence_sec=1.2)
  player = AudioPlayer()

  with mic:
      for frame in mic.frames():
          is_speech = vad.is_speech(frame)
          if buf.add(frame, is_speech):
              pcm = buf.get_utterance()
              # ... 转写、发送、播放回复
              buf.reset()
"""
from .recorder import (MicrophoneStream, record_to_file, find_usb_mic,
                       frame_rms, silence_if_quiet)
from .player import AudioPlayer
from .vad import VAD, UtteranceBuffer
from .miniaudio_backend import (is_available as audio_backend_available,
                                resolve_backend, make_player, make_mic,
                                MiniaudioPlayer, MiniaudioMic)

__all__ = [
    'MicrophoneStream',
    'record_to_file',
    'find_usb_mic',
    'frame_rms',
    'silence_if_quiet',
    'AudioPlayer',
    'VAD',
    'UtteranceBuffer',
    'audio_backend_available',
    'resolve_backend',
    'make_player',
    'make_mic',
    'MiniaudioPlayer',
    'MiniaudioMic',
]