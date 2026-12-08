# -*- coding: utf-8 -*-
"""配置加载：环境变量 → dataclass。

所有可调参数集中在这里，各模块只读 config 对象，不再各自 os.environ.get。
前缀统一为 VAS_（旧脚本的 VOICE_ 仍兼容，见 _legacy_alias）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


def _env(name: str, default: str = '') -> str:
    """读环境变量；VAS_<name> 优先，回退旧的 VOICE_<name>。"""
    v = os.environ.get('VAS_' + name)
    if v is not None and v != '':
        return v
    v = os.environ.get('VOICE_' + name)   # 兼容旧脚本
    if v is not None and v != '':
        return v
    return default


def _env_set(name: str) -> bool:
    """该配置是否被环境变量显式设置（用于自动调参不覆盖用户选择）。"""
    for prefix in ('VAS_', 'VOICE_'):
        v = os.environ.get(prefix + name)
        if v is not None and v != '':
            return True
    return False


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _bool(name: str, default: bool = False) -> bool:
    v = _env(name, '1' if default else '0').strip().lower()
    return v in ('1', 'true', 'yes', 'y', 'on')


def _list(name: str, default: str) -> list[str]:
    import re
    raw = _env(name, default)
    return [w.strip() for w in re.split(r'[,，;；]\s*', raw) if w.strip()]


@dataclass
class TTSConfig:
    """TTS 后端选择与参数。"""
    backend: str = 'edge'               # edge | qwen3 | cosyvoice | auto（edge=任何机器可用的兜底默认）
    url: str = 'http://127.0.0.1:5288'  # CosyVoice HTTP 后端地址；空串=禁用
    qwen3_url: str = 'http://127.0.0.1:5289'  # Qwen3-TTS HTTP 服务地址
    qwen3_urls: list[str] = field(default_factory=list)  # 多卡 worker 地址
    voice: str = 'zh-CN-XiaoxiaoNeural'  # edge-tts 音色
    devices: list[str] = field(default_factory=list)
    # TTS 设备多选：cpu | cuda:0 | cuda:1 …（空=不限，全部可用；
    # 勾选 cuda:i 时 Qwen3 只用第 i 个 worker 地址，多卡勾选=多卡并行）
    speaker: str = '中文女'              # CosyVoice SFT 音色
    model_dir: str = os.path.expanduser('~/models/Fun-CosyVoice3-0.5B')
    stream: bool = True                 # 是否用模型原生流式（首块延迟低得多）
    player: str = 'pw-play'             # 播放命令
    max_q: int = 8                      # 播放队列深度（自动调参会覆盖）
    priority: str = 'quality'           # latency=优先低延迟；quality=优先音色质量

    @classmethod
    def from_env(cls) -> 'TTSConfig':
        return cls(
            backend=_env('TTS_BACKEND', 'edge'),
            url=_env('TTS_URL', 'http://127.0.0.1:5288'),
            qwen3_url=_env('QWEN3_TTS_URL', 'http://127.0.0.1:5289'),
            qwen3_urls=_list('QWEN3_TTS_URLS',
                             _env('QWEN3_TTS_URL', 'http://127.0.0.1:5289')),
            voice=_env('TTS_VOICE', 'zh-CN-XiaoxiaoNeural'),
            devices=_list('TTS_DEVICES', ''),
            speaker=_env('TTS_SPEAKER', '中文女'),
            model_dir=os.path.expanduser(
                _env('COSYVOICE_MODEL', '~/models/Fun-CosyVoice3-0.5B')),
            stream=_bool('TTS_STREAM', True),
            player=_env('AUDIO_PLAYER', 'pw-play'),
            max_q=_int('TTS_MAX_Q', 8),
            priority=_env('TTS_PRIORITY', 'quality'),
        )


@dataclass
class SegConfig:
    """文本切分与预取策略。"""
    seg_chars: int = 35          # 每段字数上限
    first_max: int = 30          # 全文不超过此字数则整段合成，不拆首句
    prefetch: int = 3            # 预生成深度（段）
    max_read: int = 600          # 单次播报最大字符数

    @classmethod
    def from_env(cls) -> 'SegConfig':
        return cls(
            seg_chars=_int('SEG_CHARS', 35),
            first_max=_int('FIRST_MAX', 30),
            prefetch=_int('PREFETCH', 3),
            max_read=_int('MAX_READ', 600),
        )


@dataclass
class ASRConfig:
    backend: str = 'sensevoice'   # sensevoice | whisper
    sensevoice_model: str = os.path.expanduser(
        '~/models/models/iic--SenseVoiceSmall/snapshots/master')
    whisper_model: str = os.path.expanduser('~/models/faster-whisper-medium')
    language: str = 'zh'
    device: str = 'cpu'            # cpu | cuda | cuda:0（自动调参会覆盖）
    fallback: bool = False         # 是否把 Whisper 也加载为回退后端

    @classmethod
    def from_env(cls) -> 'ASRConfig':
        return cls(
            backend=_env('ASR_BACKEND', _env('ASR', 'sensevoice')),
            sensevoice_model=os.path.expanduser(_env(
                'SENSEVOICE_MODEL', '~/models/models/iic--SenseVoiceSmall/snapshots/master')),
            whisper_model=os.path.expanduser(
                _env('WHISPER_MODEL', '~/models/faster-whisper-medium')),
            language=_env('ASR_LANGUAGE', 'zh'),
            device=_env('ASR_DEVICE', 'cpu'),
            fallback=_bool('ASR_FALLBACK', False),
        )


@dataclass
class WakeConfig:
    backend: str = 'kws'          # kws | vad_asr | none
    kws_dir: str = os.path.expanduser(
        '~/models/sherpa-kws/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01')
    wake_words: list[str] = field(default_factory=lambda: [
        '小灵', '灵犀', '灵儿'])
    barge_words: list[str] = field(default_factory=lambda: [
        '小灵', '灵儿', '退出', '结束', '停止', '停一下', '别说了', '闭嘴'])
    #: 打断检测的音量下限（int16 刻度，与 audio.onset_rms 同口径）。
    #: 低于此音量的帧视为视频外放/远处人声，不进关键词检测器，
    #: 避免影视台词里的「停止/结束」误触发打断。调小=更灵敏。
    barge_min_rms: float = 1500.0
    active_sec: float = 10.0      # 唤醒后活跃窗口

    @classmethod
    def from_env(cls) -> 'WakeConfig':
        return cls(
            backend=_env('WAKE_BACKEND', 'kws'),
            kws_dir=os.path.expanduser(_env(
                'KWS_DIR', '~/models/sherpa-kws/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01')),
            wake_words=_list('WAKE_WORDS', '小灵,灵犀,灵儿'),
            barge_words=_list('BARGE_WORDS', '小灵,灵儿,退出,结束,停止,停一下,别说了,闭嘴'),
            barge_min_rms=_float('BARGE_MIN_RMS', 1500.0),
            active_sec=_float('ACTIVE_SEC', 10.0),
        )


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    device: str = ''              # 空=自动探测 USB 麦克风
    #: 音频 I/O 后端：auto | subprocess | miniaudio。
    #: auto=Linux 且子进程工具齐全时走子进程（既有行为），其余平台用 miniaudio。
    backend: str = 'auto'
    frame_ms: int = 30
    silence_sec: float = 1.2      # VAD 判定句末的静音时长
    onset_frames: int = 5         # 起音帧数
    onset_rms: float = 1000.0     # 人声音量门槛
    max_utterance_sec: float = 30.0

    @classmethod
    def from_env(cls) -> 'AudioConfig':
        return cls(
            sample_rate=_int('SAMPLE_RATE', 16000),
            device=_env('REC_DEV', ''),
            backend=_env('AUDIO_BACKEND', 'auto'),
            frame_ms=_int('FRAME_MS', 30),
            silence_sec=_float('SILENCE_SEC', 1.2),
            onset_frames=_int('ONSET_FRAMES', 5),
            onset_rms=_float('ONSET_RMS', 1000.0),
            max_utterance_sec=_float('MAX_UTTERANCE_SEC', 30.0),
        )


@dataclass
class LLMConfig:
    backend: str = 'opencode'     # opencode | echo（测试用）
    cli_bin: str = ''             # 空=自动探测 opencode-cli
    session: str = ''             # 空=自动解析当前目录会话
    agent: str = ''               # OpenCode agent（build/plan/...）
    # 仅旧 auto 模式兼容；MCP 主动模式由 LLM 自己决定何时 speak，不再切模型
    nothink: bool = False
    think_variant: str = 'default'  # 思考态变体名（模型默认无变体时为 default）
    # send() 统一在每条消息开头加 voice_prefix 标记；这里只放附加说明，
    # 仅会话首条消息携带，避免重复。默认为空：详细规则放在 OpenCode
    # 全局 instructions（~/.config/opencode/vas-instructions.md），
    # 无需重复；需要时可在 WebUI 里填。
    prompt_prefix: str = ''
    # 每条语音消息开头固定携带的短前缀（WebUI 可改；留空=不带前缀）
    voice_prefix: str = '【语音消息】'
    timeout: float = 300.0

    @classmethod
    def from_env(cls) -> 'LLMConfig':
        import glob
        import shutil
        cands = glob.glob(os.path.expanduser(
            '~/.config/ai.opencode.desktop/cli/*/opencode-cli'))
        return cls(
            backend=_env('LLM_BACKEND', 'opencode'),
            cli_bin=_env('OPENCODE_CLI_BIN', cands[0] if cands else (shutil.which('opencode') or '')),
            session=_env('SESSION', ''),
            agent=_env('AGENT', ''),
            nothink=_bool('NOTHINK', False),
            think_variant=_env('THINK_VARIANT', 'default'),
            prompt_prefix=_env('PROMPT_PREFIX', cls.prompt_prefix),
            timeout=_float('LLM_TIMEOUT', 300.0),
        )


@dataclass
class RuntimeConfig:
    """进程级运行参数（自动调参、预加载、日志轮转）。"""
    auto_tune: bool = True
    preload: bool = True
    tts_order: list[str] = field(default_factory=list)
    hardware: dict[str, Any] = field(default_factory=dict)
    tuning: dict[str, Any] = field(default_factory=dict)
    log_max_bytes: int = 5 * 1024 * 1024
    log_backups: int = 3

    @classmethod
    def from_env(cls) -> 'RuntimeConfig':
        return cls(
            auto_tune=_bool('AUTOTUNE', True),
            preload=_bool('PRELOAD', True),
            log_max_bytes=_int('LOG_MAX_BYTES', 5 * 1024 * 1024),
            log_backups=_int('LOG_BACKUPS', 3),
        )


@dataclass
class Config:
    tts: TTSConfig = field(default_factory=TTSConfig.from_env)
    seg: SegConfig = field(default_factory=SegConfig.from_env)
    asr: ASRConfig = field(default_factory=ASRConfig.from_env)
    wake: WakeConfig = field(default_factory=WakeConfig.from_env)
    audio: AudioConfig = field(default_factory=AudioConfig.from_env)
    llm: LLMConfig = field(default_factory=LLMConfig.from_env)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig.from_env)
    ack_dir: str = os.path.expanduser('~/.voice-acks')
    debug: bool = False

    @classmethod
    def load(cls) -> 'Config':
        cfg = cls()
        cfg.ack_dir = os.path.expanduser(_env('ACK_DIR', '~/.voice-acks'))
        cfg.debug = _bool('DEBUG', False)

        # 1) 硬件自动调参（不覆盖显式环境变量）
        if cfg.runtime.auto_tune:
            try:
                from .hardware import apply_autotune
                tuning = apply_autotune(cfg)
                cfg.runtime.tts_order = _tts_order(
                    tuning.tts_priority, cfg.tts)
            except Exception:  # noqa: BLE001
                pass

        # 2) 管理页面保存的配置优先于自动调参
        try:
            from .config_store import apply_overrides
            apply_overrides(cfg)
        except Exception:  # noqa: BLE001
            pass
        # 配置文件可能改了 backend/priority，需要按最终值重算顺序
        cfg.runtime.tts_order = _tts_order(cfg.tts.priority, cfg.tts)
        return cfg


def load_env_file(path: str = '') -> None:
    """手动 `vas auto` 时加载 ~/.config/vas/vas.env。

    systemd 会通过 EnvironmentFile 注入；前台运行时补上同样的行为，
    已存在的环境变量优先，不覆盖 shell 显式设置。
    """
    path = os.path.expanduser(
        path or os.environ.get('VAS_ENV_FILE', '~/.config/vas/vas.env'))
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        pass


def _tts_order(priority: str, tts: TTSConfig) -> list[str]:
    """按优先级给出后端尝试顺序；实际 URL 为空时由工厂过滤。"""
    if tts.backend and tts.backend != 'auto':
        # 显式指定：先指定后端，再保留 edge 兜底
        order = [tts.backend]
        if tts.backend != 'edge':
            order.append('edge')
        return order
    if (priority or 'latency').lower() == 'quality':
        return ['qwen3', 'cosyvoice', 'edge']
    return ['cosyvoice', 'qwen3', 'edge']