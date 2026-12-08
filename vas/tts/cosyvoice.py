# -*- coding: utf-8 -*-
"""CosyVoice 适配器：把本地 CosyVoice HTTP 服务适配成 Synthesizer 接口。

两种模式：
  1) HTTP 模式（默认）：调用 cosyvoice-tts-server 的 /tts 端点。
     服务端目前整段合成；若服务端支持流式端点，可切换到 stream_http()。
  2) 进程内模式（可选）：直接 import CosyVoice 模型，用原生 stream=True。
     首块延迟从 ~7s 降到 ~2s，但需要模型已加载且内存足够。

本适配器只负责"把文本变成音频字节"，不管播放、不管分段。
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import urllib.request
import wave
from typing import Iterator

from .base import AudioClip, Synthesizer


class CosyVoiceHTTP(Synthesizer):
    """通过 HTTP 调用本地 CosyVoice 服务。"""

    name = 'cosyvoice-http'
    supports_stream = False   # 当前服务端不支持流式；将来可改 True

    def __init__(self, url: str, speaker: str = '中文女', timeout: float = 60.0):
        if not url:
            raise ValueError('url 不能为空')
        self.url = url.rstrip('/')
        self.speaker = speaker
        self.timeout = timeout
        self.last_latency_ms = 0.0

    def synthesize(self, text: str) -> AudioClip | None:
        """整段合成，返回 WAV AudioClip。"""
        if not text.strip():
            return None
        req = urllib.request.Request(
            self.url + '/tts',
            data=json.dumps({'text': text, 'spk': self.speaker}).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                wav_bytes = resp.read()
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[cosyvoice-http 请求失败] %s\n' % str(e)[:120])
            return None
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        if not wav_bytes:
            return None
        return self._wav_to_clip(wav_bytes)

    def warmup(self) -> None:
        """启动时确认服务端已加载模型，并做一次短合成预热。"""
        h = self.health()
        if not h.get('online'):
            raise RuntimeError(h.get('error') or 'CosyVoice 服务不可用')
        clip = self.synthesize('你好。')
        if clip is None:
            raise RuntimeError('CosyVoice 预热合成失败')
        clip.cleanup()

    def _wav_to_clip(self, wav_bytes: bytes) -> AudioClip | None:
        """WAV 字节 → AudioClip（pcm + 元数据）。"""
        try:
            with wave.open(io.BytesIO(wav_bytes), 'rb') as w:
                sr = w.getframerate()
                ch = w.getnchannels()
                sw = w.getsampwidth()
                pcm = w.readframes(w.getnframes())
            return AudioClip(pcm=pcm, sample_rate=sr, channels=ch, sample_width=sw)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[cosyvoice-http WAV 解析失败] %s\n' % str(e)[:120])
            return None

    def health(self) -> dict:
        """检查服务是否在线。"""
        try:
            req = urllib.request.Request(self.url + '/health', method='GET')
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read())
            return {'backend': self.name, 'online': True,
                    'last_latency_ms': round(self.last_latency_ms, 1),
                    **data}
        except Exception as e:  # noqa: BLE001
            return {'backend': self.name, 'online': False, 'error': str(e)[:80]}


class CosyVoiceLocal(Synthesizer):
    """进程内直接调用 CosyVoice 模型（需已加载）。

    支持原生流式：inference_sft(stream=True) 逐块 yield，首块延迟低得多。
    """

    name = 'cosyvoice-local'
    supports_stream = True

    def __init__(self, model_dir: str, speaker: str = '中文女'):
        self.model_dir = model_dir
        self.speaker = speaker
        self._model = None
        self._sample_rate = 24000

    def _load(self):
        """懒加载模型（首次调用时）。"""
        if self._model is not None:
            return
        import os
        sys.path.insert(0, os.path.expanduser('~/CosyVoice'))
        sys.path.insert(0, os.path.expanduser('~/CosyVoice/third_party/Matcha-TTS'))
        from cosyvoice.cli.cosyvoice import AutoModel
        import torch
        print('[cosyvoice-local] 加载模型 %s …' % self.model_dir, file=sys.stderr)
        t0 = time.time()
        # AutoModel 自动识别 300M-SFT / CosyVoice2 / CosyVoice3
        # CosyVoice3 用 fp16 更稳且省显存（老模型无此参数）
        import inspect
        kwargs = {}
        if 'fp16' in inspect.signature(AutoModel.__call__).parameters:
            try:
                self._model = AutoModel(model_dir=self.model_dir,
                                        fp16=torch.cuda.is_available())
            except TypeError:
                self._model = AutoModel(model_dir=self.model_dir)
        else:
            self._model = AutoModel(model_dir=self.model_dir)
        self._spks = list(getattr(self._model.frontend, 'spk2info', {}).keys())
        self._sample_rate = self._model.sample_rate
        print('[cosyvoice-local] 模型就绪（%.1fs），音色 %s'
              % (time.time() - t0, self._spks or '无内置'), file=sys.stderr)

    def _infer(self, text: str, stream: bool):
        """统一推理入口：内置音色走 spk2info，否则回退参考音频。"""
        if not hasattr(self._model, 'inference_instruct2'):
            # 老模型（CosyVoice-300M-SFT 等）没有 instruct2，走 SFT
            return self._model.inference_sft(text, self.speaker, stream=stream)
        if self.speaker in self._spks:
            # spk 模式下 instruct2 忽略 prompt_wav/instruct_text
            return self._model.inference_instruct2(
                text, '', None, zero_shot_spk_id=self.speaker, stream=stream)
        prompt = os.path.expanduser(
            os.environ.get('VAS_TTS_PROMPT_WAV')
            or os.environ.get('VOICE_COSYVOICE_PROMPT',
                              '~/CosyVoice/asset/zero_shot_prompt.wav'))
        # CosyVoice3 要求提示文本必须包含 <|endofprompt|> 标记
        return self._model.inference_instruct2(
            text, 'You are a helpful assistant.<|endofprompt|>', prompt,
            stream=stream)

    def synthesize(self, text: str) -> AudioClip | None:
        """整段合成。"""
        if not text.strip():
            return None
        self._load()
        import torch
        parts = []
        for chunk in self._infer(text, stream=False):
            parts.append(chunk['tts_speech'])
        if not parts:
            return None
        audio = torch.cat(parts, dim=-1)
        pcm = (audio.squeeze(0).clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
        return AudioClip(pcm=pcm, sample_rate=self._sample_rate, channels=1, sample_width=2)

    def stream(self, text: str) -> Iterator[AudioClip]:
        """流式合成，逐块 yield。"""
        if not text.strip():
            return
        self._load()
        import torch
        for chunk in self._infer(text, stream=True):
            audio = chunk['tts_speech']
            pcm = (audio.squeeze(0).clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
            yield AudioClip(pcm=pcm, sample_rate=self._sample_rate, channels=1, sample_width=2)

    def warmup(self) -> None:
        self._load()

    def health(self) -> dict:
        return {'backend': self.name, 'loaded': self._model is not None}