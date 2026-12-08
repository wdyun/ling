# -*- coding: utf-8 -*-
"""播放器模块：把 AudioClip 或文件路径交给外部播放命令。

支持 PipeWire (pw-play)、ALSA (aplay) 等；默认 pw-play。
流式播放时，每块音频独立起一个播放进程，前一块播完后一块自动接上。
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import wave
from typing import Iterator

from ..tts.base import AudioClip


class AudioPlayer:
    """外部播放器封装（pw-play / aplay）。

    用法：
      player = AudioPlayer()
      player.play(clip)           # 阻塞播放一段音频
      player.play_stream(chunks)  # 流式播放，chunks 是 Iterator[AudioClip]
    """

    def __init__(self, command: str = 'pw-play'):
        self.command = command

    def play(self, clip: AudioClip) -> bool:
        """播放一段音频（阻塞）。成功返回 True。"""
        if clip.path:
            # 已是文件，直接播
            return self._play_file(clip.path)
        if not clip.pcm:
            return False
        # PCM → WAV → 临时文件 → 播放
        fd, path = tempfile.mkstemp(suffix='.wav', prefix='play-')
        try:
            with os.fdopen(fd, 'wb') as f:
                with wave.open(f, 'wb') as w:
                    w.setnchannels(clip.channels)
                    w.setsampwidth(clip.sample_width)
                    w.setframerate(clip.sample_rate)
                    w.writeframes(clip.pcm)
            ok = self._play_file(path)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        return ok

    def play_stream(self, chunks: Iterator[AudioClip]) -> bool:
        """流式播放：逐块播放，前一块播完后一块自动接上。

        返回是否至少播了一块。
        """
        got_any = False
        for clip in chunks:
            if self.play(clip):
                got_any = True
        return got_any

    def _play_file(self, path: str) -> bool:
        """播放文件（阻塞）。"""
        try:
            r = subprocess.run(
                [self.command, path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
            return r.returncode == 0
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[播放器失败] %s\n' % str(e)[:120])
            return False

    def play_async(self, clip: AudioClip) -> subprocess.Popen | None:
        """异步播放（不阻塞），返回进程句柄。调用方负责 terminate/wait。"""
        if clip.path:
            return self._spawn(clip.path)
        if not clip.pcm:
            return None
        fd, path = tempfile.mkstemp(suffix='.wav', prefix='play-')
        with os.fdopen(fd, 'wb') as f:
            with wave.open(f, 'wb') as w:
                w.setnchannels(clip.channels)
                w.setsampwidth(clip.sample_width)
                w.setframerate(clip.sample_rate)
                w.writeframes(clip.pcm)
        proc = self._spawn(path)
        if proc:
            # 进程结束后删文件（简化：不等待，依赖 OS 清理临时目录）
            pass
        return proc

    def _spawn(self, path: str) -> subprocess.Popen | None:
        """启动播放进程（非阻塞）。"""
        try:
            return subprocess.Popen(
                [self.command, path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[播放器启动失败] %s\n' % str(e)[:120])
            return None