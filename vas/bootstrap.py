# -*- coding: utf-8 -*-
"""组件组装：把配置变成可运行的 TTS/ASR/LLM 对象。

集中在这里的好处是 cmd_auto、MCP、测试可以用同一套后端选择逻辑，
不会出现「主流程用 Qwen3、WebUI 用 CosyVoice」的割裂。
"""
from __future__ import annotations

import logging
from typing import Any

from .asr import FallbackTranscriber, SenseVoice, Whisper
from .llm import OpenCodeCLI
from .runtime import preload_models
from .tts import FallbackSynthesizer


def build_asr(cfg) -> FallbackTranscriber:
    primary = (cfg.asr.backend or 'sensevoice').lower()
    backends = []
    if primary == 'whisper':
        backends.append(Whisper(cfg.asr.whisper_model, cfg.asr.language))
        if cfg.asr.fallback:
            backends.append(SenseVoice(cfg.asr.sensevoice_model,
                                       cfg.asr.language, cfg.asr.device))
    else:
        backends.append(SenseVoice(cfg.asr.sensevoice_model,
                                   cfg.asr.language, cfg.asr.device))
        if cfg.asr.fallback:
            backends.append(Whisper(cfg.asr.whisper_model, cfg.asr.language))
    return FallbackTranscriber(backends, cooldown_sec=60.0)


def build_llm(cfg) -> OpenCodeCLI:
    return OpenCodeCLI(
        cfg.llm.cli_bin, cfg.llm.session, cfg.llm.nothink,
        cfg.llm.prompt_prefix, cfg.llm.think_variant, cfg.llm.agent,
        cfg.llm.voice_prefix)


def preload_all(cfg, synth=None, asr=None,
                wake=None, barge=None, llm=None,
                state=None) -> list[dict[str, Any]]:
    """启动时把所有会用到的模型都加载好，避免第一次对话时才冷启动。

    组件可能为 None（组装失败时调用方传入），逐项跳过。
    """
    steps: list[tuple[str, Any]] = []
    if cfg.runtime.preload:
        if synth is not None:
            steps.append(('TTS 后端', synth.warmup))
        if asr is not None:
            steps.append(('ASR 模型', asr.warmup))
        if wake is not None:
            steps.append(('唤醒词模型', wake.warmup))
        if barge is not None:
            steps.append(('打断词模型', barge.warmup))
        if llm is not None:
            steps.append(('LLM 会话', llm.resolve_session))
    results = preload_models(steps) if steps else []
    report = [r.to_dict() for r in results]
    if state is not None:
        state.set_models({
            'preload': report,
            'tts': synth.health() if synth is not None else {},
            'asr': asr.health() if asr is not None else {},
            'wake': wake.health() if wake is not None else {},
            'barge': barge.health() if barge is not None else {},
        })
    return report


def health_snapshot(synth, asr, wake=None, barge=None, llm=None) -> dict:
    return {
        'tts': synth.health(),
        'asr': asr.health(),
        'wake': wake.health() if wake is not None else {},
        'barge': barge.health() if barge is not None else {},
        'llm': llm.health() if llm is not None else {},
    }


def log_preload(report: list[dict[str, Any]]) -> None:
    log = logging.getLogger('vas')
    for item in report:
        if not item.get('ok'):
            log.warning('预加载未完成: %s (%s)', item.get('name'),
                        item.get('detail'))
