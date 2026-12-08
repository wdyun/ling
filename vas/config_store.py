# -*- coding: utf-8 -*-
"""WebUI/命令行可持久化的配置覆盖层。

优先级：环境变量（部署级） < 配置文件（用户级） < 运行期自动调参？
实际顺序是：环境变量 → 硬件自动调参 → 配置文件。这样在管理页面保存的
选项会覆盖自动推导值，而部署脚本里的环境变量仍可作为默认值。

文件默认位于 ~/.config/vas/config.json，可用 VAS_CONFIG 覆盖。
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from typing import Any

CONFIG_PATH = os.path.expanduser(
    os.environ.get('VAS_CONFIG', '~/.config/vas/config.json'))

_LOCK = threading.Lock()

# 允许从 API 写入的字段（白名单，避免把任意属性写进配置）
ALLOWED: dict[str, set[str]] = {
    'llm': {'prompt_prefix', 'voice_prefix', 'session', 'agent',
            'nothink', 'timeout', 'think_variant'},
    'wake': {'backend', 'wake_words', 'barge_words', 'barge_min_rms',
             'active_sec'},
    'asr': {'backend', 'language', 'device', 'sensevoice_model',
            'whisper_model', 'fallback'},
    'tts': {'backend', 'priority', 'url', 'qwen3_url', 'qwen3_urls',
            'voice', 'speaker', 'stream', 'max_q', 'devices'},
    'seg': {'seg_chars', 'first_max', 'prefetch', 'max_read'},
    'audio': {'frame_ms', 'silence_sec', 'onset_rms', 'onset_frames',
              'max_utterance_sec'},
}


def config_path() -> str:
    return os.path.expanduser(CONFIG_PATH)


def load_config() -> dict[str, Any]:
    """读取配置文件；不存在/损坏时返回空 dict。"""
    path = config_path()
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _atomic_write(data: dict[str, Any]) -> None:
    path = config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.vas-config-', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass


def save_patch(patch: dict[str, Any]) -> dict[str, Any]:
    """合并写入一个 section→字段 的补丁，返回写入后的完整配置。"""
    with _LOCK:
        data = load_config()
        for section, values in (patch or {}).items():
            if section not in ALLOWED or not isinstance(values, dict):
                continue
            clean = {k: v for k, v in values.items() if k in ALLOWED[section]}
            if not clean:
                continue
            current = data.get(section)
            if not isinstance(current, dict):
                current = {}
            current.update(clean)
            data[section] = current
        _atomic_write(data)
        return data


def replace_section(section: str, values: dict[str, Any]) -> dict[str, Any]:
    """整段替换（用于删除某个字段时）。"""
    if section not in ALLOWED:
        raise ValueError('未知配置段: %s' % section)
    with _LOCK:
        data = load_config()
        data[section] = {k: v for k, v in (values or {}).items()
                         if k in ALLOWED[section]}
        _atomic_write(data)
        return data


def clear() -> None:
    with _LOCK:
        try:
            os.unlink(config_path())
        except OSError:
            pass


def apply_overrides(cfg: Any, data: dict[str, Any] | None = None) -> None:
    """把配置文件里的字段写回 Config 对象。

    只处理白名单字段；类型由 dataclass 现有类型决定，尽量温和转换。
    """
    data = load_config() if data is None else data
    for section, values in data.items():
        target = getattr(cfg, section, None)
        if target is None or not isinstance(values, dict):
            continue
        for key, value in values.items():
            if key not in ALLOWED.get(section, set()):
                continue
            if not hasattr(target, key):
                continue
            current = getattr(target, key)
            try:
                if isinstance(current, bool):
                    value = bool(value)
                elif isinstance(current, int) and not isinstance(current, bool):
                    value = int(value)
                elif isinstance(current, float):
                    value = float(value)
                elif isinstance(current, list):
                    if isinstance(value, str):
                        value = [x.strip() for x in value.replace('，', ',')
                                 .split(',') if x.strip()]
                    elif not isinstance(value, list):
                        value = list(value)
                    value = [str(x) for x in value]
                elif isinstance(current, str):
                    value = '' if value is None else str(value)
            except (TypeError, ValueError):
                continue
            setattr(target, key, value)
