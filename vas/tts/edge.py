# -*- coding: utf-8 -*-
"""edge-tts 适配器：微软云端 TTS，作为本地模型的回退。

edge-tts 是命令行工具，调用简单但依赖网络；音色多、质量稳定，
适合在本地 CosyVoice 挂掉时兜底。
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import os
import wave

from .base import AudioClip, Synthesizer


class EdgeTTS(Synthesizer):
    """通过 edge-tts 命令行合成 MP3。"""

    name = 'edge-tts'
    supports_stream = False   # edge-tts 不支持流式，只能整段

    def __init__(self, voice: str = 'zh-CN-XiaoxiaoNeural', timeout: float = 30.0):
        self.voice = voice
        self.timeout = timeout

    def synthesize(self, text: str) -> AudioClip | None:
        """整段合成 MP3，落盘后返回 path（播放器直接播放）。"""
        if not text.strip():
            return None
        fd, path = tempfile.mkstemp(suffix='.mp3', prefix='edge-')
        os.close(fd)
        try:
            # 用当前解释器 -m edge_tts，避免 systemd/PATH 里找不到 entrypoint
            r = subprocess.run(
                [sys.executable, '-m', 'edge_tts', '--voice', self.voice,
                 '--text', text, '--write-media', path],
                capture_output=True, text=True, timeout=self.timeout)
            if r.returncode != 0:
                sys.stderr.write('[edge-tts 失败] %s\n' % (r.stderr or '')[:120])
                os.unlink(path)
                return None
            # edge-tts 输出 MP3。转成 WAV 后返回 PCM：
            # 1) pw-play/aplay 对 MP3 支持不一定完整；
            # 2) MCP/统计需要 duration，路径型 clip 的 duration 是 0。
            wav_path = path + '.wav'
            try:
                if shutil.which('ffmpeg'):
                    conv = subprocess.run(
                        ['ffmpeg', '-y', '-loglevel', 'error', '-i', path,
                         '-ar', '24000', '-ac', '1', '-sample_fmt', 's16',
                         wav_path],
                        capture_output=True, timeout=self.timeout)
                    if conv.returncode == 0:
                        with wave.open(wav_path, 'rb') as w:
                            sr = w.getframerate()
                            pcm = w.readframes(w.getnframes())
                        try:
                            os.unlink(path)
                        except OSError:
                            pass
                        return AudioClip(pcm=pcm, sample_rate=sr,
                                         channels=1, sample_width=2)
            except (OSError, subprocess.SubprocessError, wave.Error):
                pass
            finally:
                try:
                    if os.path.exists(wav_path):
                        os.unlink(wav_path)
                except OSError:
                    pass
            # 没有 ffmpeg 时保留 MP3 文件路径，交给播放器
            return AudioClip(pcm=b'', path=path, sample_rate=24000)
        except subprocess.TimeoutExpired:
            sys.stderr.write('[edge-tts 超时]\n')
            try:
                os.unlink(path)
            except OSError:
                pass
            return None
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[edge-tts 异常] %s\n' % str(e)[:120])
            try:
                os.unlink(path)
            except OSError:
                pass
            return None

    def warmup(self) -> None:
        """只检查 Python 模块是否存在，不在这里访问网络。"""
        if importlib.util.find_spec('edge_tts') is None:
            raise RuntimeError('edge_tts 模块未安装')

    def health(self) -> dict:
        """只检查模块是否存在；不在状态轮询里访问网络。"""
        return {'backend': self.name,
                'available': importlib.util.find_spec('edge_tts') is not None}