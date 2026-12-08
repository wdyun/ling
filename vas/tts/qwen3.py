# -*- coding: utf-8 -*-
"""Qwen3-TTS 适配器：调用本地 qwen3-tts-server 的 /tts 端点。

服务端（~/bin/qwen3-tts-server）跑在独立 venv（~/qwen-tts-env），
避免与主环境的 transformers 版本冲突。

接口与 CosyVoiceHTTP 一致（Synthesizer），额外支持参考音频克隆参数：
  ref_audio / ref_text 指定克隆音色；默认用服务端的内置参考音频。
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import urllib.request
import wave

from .base import AudioClip, Synthesizer


class Qwen3HTTP(Synthesizer):
    """通过 HTTP 调用本地 Qwen3-TTS 服务。"""

    name = 'qwen3-http'
    supports_stream = False   # 服务端整段合成

    def __init__(self, url: str = 'http://127.0.0.1:5289', timeout: float = 120.0,
                 ref_audio: str = '', ref_text: str = ''):
        if not url:
            raise ValueError('url 不能为空')
        self.url = url.rstrip('/')
        self.timeout = timeout
        self.ref_audio = ref_audio
        self.ref_text = ref_text
        self.last_latency_ms = 0.0

    def synthesize(self, text: str, ref_audio: str = '',
                   ref_text: str = '') -> AudioClip | None:
        """整段合成。ref_audio/ref_text 为空用实例默认/服务端默认。"""
        if not text.strip():
            return None
        ref_audio = (ref_audio or os.environ.get('VAS_TTS_PROMPT_WAV')
                     or self.ref_audio)
        ref_text = (ref_text or os.environ.get('VAS_TTS_PROMPT_TEXT')
                    or self.ref_text)
        payload = {'text': text}
        if ref_audio:
            payload['ref_audio'] = ref_audio
        if ref_text:
            payload['ref_text'] = ref_text
        req = urllib.request.Request(
            self.url + '/tts',
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                wav_bytes = resp.read()
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[qwen3-http 请求失败] %s\n' % str(e)[:120])
            return None
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        if not wav_bytes:
            return None
        return self._wav_to_clip(wav_bytes)

    def warmup(self, wait_sec: float = 30.0) -> None:
        """启动时等服务端就绪，并做一次短合成预热推理缓存。

        systemd 同时拉起 TTS worker 和助手时，worker 可能还在加载模型；
        这里最多等 30 秒，避免第一次预热因 connection refused 把熔断器
        直接打开。
        """
        deadline = time.monotonic() + max(0.0, wait_sec)
        last = ''
        while True:
            h = self.health()
            if h.get('online'):
                break
            last = h.get('error') or 'Qwen3-TTS 服务不可用'
            if time.monotonic() >= deadline:
                raise RuntimeError(last)
            time.sleep(0.5)
        clip = self.synthesize('你好。')
        if clip is None:
            raise RuntimeError('Qwen3-TTS 预热合成失败')
        clip.cleanup()

    def _wav_to_clip(self, wav_bytes: bytes) -> AudioClip | None:
        try:
            with wave.open(io.BytesIO(wav_bytes), 'rb') as w:
                sr = w.getframerate()
                ch = w.getnchannels()
                sw = w.getsampwidth()
                pcm = w.readframes(w.getnframes())
            return AudioClip(pcm=pcm, sample_rate=sr, channels=ch, sample_width=sw)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[qwen3-http WAV 解析失败] %s\n' % str(e)[:120])
            return None

    def health(self) -> dict:
        try:
            req = urllib.request.Request(self.url + '/health', method='GET')
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read())
            return {'backend': self.name, 'online': True,
                    'last_latency_ms': round(self.last_latency_ms, 1),
                    **data}
        except Exception as e:  # noqa: BLE001
            return {'backend': self.name, 'online': False, 'error': str(e)[:80]}