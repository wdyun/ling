#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-TTS HTTP worker（可指定 GPU/端口）。

用法（用 qwen-tts-env 的解释器运行）：
  /home/wd/qwen-tts-env/bin/python scripts/qwen3_tts_server.py \
      --device cuda:0 --port 5289

环境变量：
  QWEN3_TTS_MODEL / QWEN3_TTS_DEVICE / QWEN3_TTS_PORT
  QWEN3_TTS_REF_AUDIO / QWEN3_TTS_REF_TEXT / QWEN3_TTS_LOG
  QWEN3_TTS_DTYPE=bf16|fp16
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_MODEL = '/home/wd/models/Qwen3-TTS-0.6B-Base'
DEFAULT_REF_AUDIO = '/home/wd/ling/assets/audio/ref_default.mp3'
DEFAULT_REF_TEXT = ('春天来了，花儿开了，阳光穿过窗户洒在桌面上。'
                    '今天天气很好，适合出门散步。')

_model = None
_model_lock = threading.Lock()
_server_lock = threading.Lock()
_prompt_cache: dict[tuple, object] = {}
_prompt_lock = threading.Lock()
_prompt_cache_max = int(os.environ.get('QWEN3_TTS_PROMPT_CACHE', '8'))
_audio_cache: dict[tuple, bytes] = {}
_audio_lock = threading.Lock()
_audio_cache_max = int(os.environ.get('QWEN3_TTS_AUDIO_CACHE', '64'))
_device = os.environ.get('QWEN3_TTS_DEVICE', 'cuda:0')
_model_dir = os.environ.get('QWEN3_TTS_MODEL', DEFAULT_MODEL)
_log_path = os.environ.get('QWEN3_TTS_LOG',
                           '/home/wd/ling/qwen3-tts.log')
_dtype_name = os.environ.get('QWEN3_TTS_DTYPE', 'bf16').lower()
# 默认保持模型原始行为（False）；实测 True 下长句更容易生成异常长音频
_non_streaming = os.environ.get('QWEN3_TTS_NON_STREAMING', '0') != '0'


def log(msg: str) -> None:
    line = time.strftime('%H:%M:%S ') + msg
    try:
        with open(_log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except OSError:
        pass
    try:
        if sys.stderr.isatty():
            sys.stderr.write(line + '\n')
            sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def get_model():
    global _model
    with _model_lock:
        if _model is not None:
            return _model
        import torch
        from qwen_tts import Qwen3TTSModel
        dtype = torch.float16 if _dtype_name == 'fp16' else torch.bfloat16
        log('[qwen3-tts:%s] 加载模型 %s …' % (_device, _model_dir))
        t0 = time.time()
        _model = Qwen3TTSModel.from_pretrained(
            _model_dir, device_map=_device, dtype=dtype)
        log('[qwen3-tts:%s] 模型就绪（%.1fs）' % (_device, time.time() - t0))
        return _model


def _ref_key(ref_audio: str, ref_text: str) -> tuple:
    try:
        stat = os.stat(ref_audio)
        return (os.path.abspath(ref_audio), stat.st_mtime_ns, stat.st_size,
                ref_text or '')
    except OSError:
        return (ref_audio, 0, 0, ref_text or '')


def get_voice_prompt(ref_audio: str, ref_text: str):
    """缓存参考音频的 voice clone prompt。

    旧实现每次 generate_voice_clone(ref_audio=...) 都会重新读音频、重采样、
    跑说话人/语义编码器；同一音色下这部分是纯浪费。缓存后每段合成只做
    「文本 → 音频 token」。
    """
    key = _ref_key(ref_audio, ref_text)
    with _prompt_lock:
        prompt = _prompt_cache.get(key)
    if prompt is not None:
        return prompt
    model = get_model()
    prompt = model.create_voice_clone_prompt(
        ref_audio=ref_audio, ref_text=ref_text)
    with _prompt_lock:
        if len(_prompt_cache) >= _prompt_cache_max:
            _prompt_cache.pop(next(iter(_prompt_cache)))
        _prompt_cache[key] = prompt
    log('[qwen3-tts:%s] 已缓存参考音色 prompt：%s'
        % (_device, os.path.basename(ref_audio)))
    return prompt


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == '/health':
            body = json.dumps({
                'status': 'ok',
                'model': os.path.basename(_model_dir),
                'device': _device,
                'pid': os.getpid(),
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path != '/tts':
            self.send_response(404)
            self.end_headers()
            return
        n = int(self.headers.get('Content-Length', 0) or 0)
        try:
            data = json.loads(self.rfile.read(n) or b'{}')
        except ValueError:
            self.send_response(400)
            self.end_headers()
            return
        text = (data.get('text') or '').strip()
        ref_audio = data.get('ref_audio') or os.environ.get(
            'QWEN3_TTS_REF_AUDIO', DEFAULT_REF_AUDIO)
        ref_text = data.get('ref_text') or os.environ.get(
            'QWEN3_TTS_REF_TEXT', DEFAULT_REF_TEXT)
        if not text:
            self.send_response(400)
            self.end_headers()
            return
        gen_kwargs = {}
        if 'do_sample' in data:
            gen_kwargs['do_sample'] = bool(data['do_sample'])
        if data.get('max_new_tokens'):
            gen_kwargs['max_new_tokens'] = int(data['max_new_tokens'])
        non_streaming = bool(data.get(
            'non_streaming_mode', _non_streaming))
        cache_key = (text, _ref_key(ref_audio, ref_text),
                     tuple(sorted(gen_kwargs.items())), non_streaming)
        with _audio_lock:
            cached = _audio_cache.get(cache_key)
        if cached is not None:
            self.send_response(200)
            self.send_header('Content-Type', 'audio/wav')
            self.send_header('Content-Length', str(len(cached)))
            self.send_header('X-TTS-Cache', 'hit')
            self.end_headers()
            self.wfile.write(cached)
            return
        try:
            import soundfile as sf
            import torch
            model = get_model()
            prompt = get_voice_prompt(ref_audio, ref_text)
            t0 = time.time()
            # 单个 worker 内串行；跨卡并行由多个 worker 进程完成
            with _server_lock, torch.inference_mode():
                wavs, sr = model.generate_voice_clone(
                    text=text, language='Chinese',
                    voice_clone_prompt=prompt,
                    non_streaming_mode=non_streaming,
                    **gen_kwargs)
            dur = len(wavs[0]) / sr
            log('[qwen3-tts:%s] 合成 %.1fs 音频，耗时 %.1fs'
                % (_device, dur, time.time() - t0))
            buf = io.BytesIO()
            sf.write(buf, wavs[0], sr, format='WAV', subtype='PCM_16')
            body = buf.getvalue()
            with _audio_lock:
                if len(_audio_cache) >= _audio_cache_max:
                    _audio_cache.pop(next(iter(_audio_cache)))
                _audio_cache[cache_key] = body
            self.send_response(200)
            self.send_header('Content-Type', 'audio/wav')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('X-TTS-Cache', 'miss')
            self.end_headers()
            self.wfile.write(body)
        except Exception as e:  # noqa: BLE001
            import traceback
            log('[qwen3-tts:%s 合成失败] %s\n%s'
                % (_device, str(e)[:200], traceback.format_exc()[-500:]))
            try:
                self.send_response(500)
                self.end_headers()
            except Exception:  # noqa: BLE001
                pass


def main() -> int:
    global _device
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default=os.environ.get(
        'QWEN3_TTS_DEVICE', 'cuda:0'))
    ap.add_argument('--port', type=int, default=int(os.environ.get(
        'QWEN3_TTS_PORT', '5289')))
    args = ap.parse_args()
    _device = args.device
    log('[qwen3-tts:%s] 启动 HTTP 服务，端口 %d' % (_device, args.port))
    get_model()
    # 启动时就编码默认参考音色，避免第一次用户请求再花时间
    try:
        get_voice_prompt(
            os.environ.get('QWEN3_TTS_REF_AUDIO', DEFAULT_REF_AUDIO),
            os.environ.get('QWEN3_TTS_REF_TEXT', DEFAULT_REF_TEXT))
    except Exception as e:  # noqa: BLE001
        log('[qwen3-tts:%s] 参考音色预编码失败: %s'
            % (_device, str(e)[:120]))
    log('[qwen3-tts:%s] 开始服务' % _device)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.daemon_threads = True
    server.serve_forever()
    return 0


if __name__ == '__main__':
    sys.path.insert(0, '/home/wd/qwen-tts-env/lib/python3.12/site-packages')
    sys.exit(main())
