# -*- coding: utf-8 -*-
"""VAD（语音活动检测）：webrtcvad 封装 + 能量门槛双保险。

用于实时流式录音时判断"有没有人在说话"，切分句子。
"""
from __future__ import annotations

import numpy as np


class VAD:
    """webrtcvad 封装，加上 RMS 能量门槛过滤杂音。

    用法：
      vad = VAD(sample_rate=16000, aggression=2, rms_gate=1000)
      if vad.is_speech(frame):
          # 有人在说话
          ...
    """

    def __init__(self, sample_rate: int = 16000, aggression: int = 2, rms_gate: float = 1000.0):
        import webrtcvad
        self.vad = webrtcvad.Vad(aggression)
        self.sample_rate = sample_rate
        self.rms_gate = rms_gate

    def is_speech(self, frame: bytes) -> bool:
        """判断一帧音频是否包含语音（webrtcvad + RMS 双保险）。"""
        try:
            vad_hit = self.vad.is_speech(frame, self.sample_rate)
        except Exception:  # noqa: BLE001
            vad_hit = False
        rms = self.rms(frame)
        return vad_hit and rms > self.rms_gate

    def rms(self, frame: bytes) -> float:
        """计算一帧的 RMS（均方根）音量。"""
        if not len(frame):
            return 0.0
        a = np.frombuffer(frame, dtype=np.int16)
        return float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))


class UtteranceBuffer:
    """VAD 切句缓冲区：累积帧，检测静音停顿后输出完整句子。

    用法：
      buf = UtteranceBuffer(silence_sec=1.2, frame_ms=30)
      for frame in mic.frames():
          if buf.add(frame):
              # 一句话结束，buf.get_utterance() 返回 PCM 字节
              pcm = buf.get_utterance()
              buf.reset()
    """

    def __init__(self, silence_sec: float = 1.2, frame_ms: int = 30,
                 max_frames: int = 1000, onset_frames: int = 3):
        self.silence_frames = int(silence_sec * 1000 / frame_ms)
        self.max_frames = max_frames
        self.onset_frames = max(1, int(onset_frames))
        self.buffer = bytearray()
        self.silence_count = 0
        self.frame_count = 0
        self.speech_run = 0       # 连续语音帧数（起音判定）
        self.has_speech = False   # 是否检测到过有效语音

    def add(self, frame: bytes, is_speech: bool) -> bool:
        """添加一帧，返回是否达到句子结束条件（静音超时或最大长度）。

        只有先检测到连续 ``onset_frames`` 帧语音才开始成句；
        纯静音不会返回 True，避免把环境噪声/自身播报送去 ASR。
        """
        self.buffer += frame
        self.frame_count += 1
        if is_speech:
            self.speech_run += 1
            if self.speech_run >= self.onset_frames:
                self.has_speech = True
            self.silence_count = 0
        else:
            self.speech_run = 0
            self.silence_count += 1

        if self.frame_count >= self.max_frames:
            if self.has_speech:
                return True
            self.reset()
            return False

        if self.silence_count >= self.silence_frames:
            if self.has_speech:
                return True
            # 一直没人说话：丢弃静音，继续等，不要触发 ASR
            self.reset()
        return False

    def get_utterance(self) -> bytes:
        """返回累积的 PCM 字节。"""
        return bytes(self.buffer)

    def reset(self) -> None:
        """清空缓冲区。"""
        self.buffer = bytearray()
        self.silence_count = 0
        self.frame_count = 0
        self.speech_run = 0
        self.has_speech = False