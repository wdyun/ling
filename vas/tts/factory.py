# -*- coding: utf-8 -*-
"""按配置/硬件自动组装 TTS 后端链。"""
from __future__ import annotations

import json
import os

from .base import FallbackSynthesizer, Synthesizer
from .cosyvoice import CosyVoiceHTTP
from .edge import EdgeTTS
from .qwen3 import Qwen3HTTP
from .qwen3_pool import Qwen3Pool


def _default_ref_audio() -> tuple[str, str]:
    """读取管理页面保存的默认克隆音色 (音频路径, 参考文本)。

    环境变量优先（WebUI 设置默认音色时会实时写入），但参考文本缺省时
    从 voices.json 补齐，避免旧环境只设了 WAV 路径导致克隆文本为空。
    """
    env = os.environ.get('VAS_TTS_PROMPT_WAV', '')
    env_text = os.environ.get('VAS_TTS_PROMPT_TEXT', '')
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))), 'assets', 'voices.json')
    file_ref = file_text = ''
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        name = data.get('default') or ''
        file_ref = (data.get('voices') or {}).get(name, '') or ''
        file_text = (data.get('texts') or {}).get(name, '') or ''
    except (OSError, ValueError):
        pass
    if env:
        return os.path.expanduser(env), env_text or file_text
    return (os.path.expanduser(file_ref) if file_ref else '',
            env_text or file_text)


def build_synthesizer(cfg) -> FallbackSynthesizer:
    """构造带回退/熔断的合成器。

    - backend=auto：按 runtime.tts_order（由硬件/优先级推导）尝试；
    - backend=qwen3/cosyvoice/edge：显式指定，仍保留 edge 兜底；
    - 服务 URL 为空的后端自动跳过，避免无意义的重试。
    """
    explicit = (cfg.tts.backend or 'auto').strip().lower()
    if explicit != 'auto':
        order = [explicit]
        if explicit != 'edge':
            order.append('edge')
    else:
        order = list(cfg.runtime.tts_order or ['cosyvoice', 'qwen3', 'edge'])

    seen: set[str] = set()
    backends: list[Synthesizer] = []
    for name in order:
        name = name.strip().lower()
        if name == 'http':          # 旧配置名
            name = 'cosyvoice'
        elif name in ('null', 'none', ''):
            name = 'edge'
        if name in seen:
            continue
        seen.add(name)
        if name == 'qwen3':
            urls = cfg.tts.qwen3_urls or [cfg.tts.qwen3_url]
            urls = [u for u in urls if u]
            # 设备多选过滤：cuda:i → 第 i 个 worker 地址（端口 5289+i）；
            # 只勾 CPU（未选任何 cuda）时跳过本地 Qwen3，回退 edge
            devs = [d.strip().lower() for d in (cfg.tts.devices or [])]
            if devs and not any(d.startswith('cuda:') for d in devs):
                urls = []
            elif devs:
                picked: list[str] = []
                for d in devs:
                    if not d.startswith('cuda:'):
                        continue
                    try:
                        i = int(d.split(':', 1)[1])
                    except ValueError:
                        continue
                    if 0 <= i < len(urls) and urls[i] not in picked:
                        picked.append(urls[i])
                urls = picked
            if urls:
                ref_audio, ref_text = _default_ref_audio()
                if len(urls) > 1:
                    backends.append(Qwen3Pool(
                        urls, timeout=30.0,
                        ref_audio=ref_audio, ref_text=ref_text))
                else:
                    backends.append(Qwen3HTTP(
                        urls[0], timeout=30.0,
                        ref_audio=ref_audio, ref_text=ref_text))
        elif name == 'cosyvoice' and cfg.tts.url:
            backends.append(CosyVoiceHTTP(
                cfg.tts.url, cfg.tts.speaker, timeout=60.0))
        elif name == 'edge':
            backends.append(EdgeTTS(cfg.tts.voice))

    if not backends:
        backends.append(EdgeTTS(cfg.tts.voice))
    return FallbackSynthesizer(backends, cooldown_sec=30.0)
