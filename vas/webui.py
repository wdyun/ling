# -*- coding: utf-8 -*-
"""管理页面：运行状态、对话记录、延迟指标、音色管理、配置持久化。

设计原则：
- 只监听 127.0.0.1；不引入外部前端依赖，离线可用；
- 页面只读 RuntimeState，不直接碰主循环内部；
- 音色试听优先走 TTS HTTP 服务，避免在助手进程里再加载一份模型；
- 配置写入 ~/.config/vas/config.json，重启后仍然生效。
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import config_store
from .config import Config
from .hardware import SystemSampler
from .state import RuntimeState
from .tts import CosyVoiceHTTP, EdgeTTS, Qwen3HTTP, Qwen3Pool
from .tts.base import AudioClip


def _clip_to_wav(clip: AudioClip) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(clip.channels)
        w.setsampwidth(clip.sample_width)
        w.setframerate(clip.sample_rate)
        w.writeframes(clip.pcm)
    return buf.getvalue()


# —— TTS 模型傻瓜式下载（ModelScope 后台任务）——
# 目标路径与服务实际加载路径一致：下完重启即用，无需碰命令行
TTS_MODEL_SPECS = {
    # backend: (ModelScope 模型 ID, 预估大小 MB, 目标目录的默认值)
    'qwen3': ('Qwen/Qwen3-TTS-12Hz-0.6B-Base', 2400,
              '~/models/Qwen3-TTS-0.6B-Base'),
    'cosyvoice': ('iic/CosyVoice-300M-SFT', 5400, None),  # None=用 config
}
_DL = {'backend': None, 'state': 'idle', 'error': '', 'log': ''}
_DL_LOCK = threading.Lock()


def _dl_target_dir(backend: str, cfg: Config) -> str:
    if backend == 'qwen3':
        return os.path.expanduser(
            os.environ.get('QWEN3_TTS_MODEL',
                           TTS_MODEL_SPECS['qwen3'][2]))
    return cfg.tts.model_dir  # cosyvoice


def _dir_mb(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total // (1024 * 1024)


def _dl_status(cfg: Config) -> dict:
    with _DL_LOCK:
        st = dict(_DL)
    b = st.get('backend')
    if b in TTS_MODEL_SPECS:
        st['target_mb'] = _dir_mb(_dl_target_dir(b, cfg))
        st['expect_mb'] = TTS_MODEL_SPECS[b][1]
    return st


def _dl_worker(backend: str, cfg: Config):
    mid, _mb, _dft = TTS_MODEL_SPECS[backend]
    target = _dl_target_dir(backend, cfg)
    os.makedirs(target, exist_ok=True)
    cli = shutil.which('modelscope') or os.path.join(
        os.path.dirname(sys.executable), 'modelscope')
    try:
        r = subprocess.run(
            [cli, 'download', '--model', mid, '--local_dir', target],
            capture_output=True, text=True, timeout=3600)
        ok = r.returncode == 0
        err = (r.stderr or r.stdout or '').strip()[-400:]
    except Exception as e:  # noqa: BLE001
        ok, err = False, str(e)
    with _DL_LOCK:
        _DL['state'] = 'done' if ok else 'error'
        _DL['error'] = '' if ok else err


class WebUI:
    """Web 管理服务。"""

    def __init__(self, config: Config, port: int = 8765,
                 state: RuntimeState | None = None,
                 synth=None, preload_report: list[dict] | None = None,
                 llm=None, mic=None, vad=None):
        self.config = config
        self.port = port
        self.state = state or RuntimeState()
        self.synth = synth
        self.llm = llm
        self.mic = mic
        # VAD 实例引用：调唤醒音量门限时热应用（rms_gate 每帧读取）
        self.vad = vad
        self.sampler = SystemSampler()
        self.preload_report = preload_report or []
        self.lock = threading.RLock()
        self._qwen3_pool = None
        self._qwen3_pool_urls: tuple[str, ...] = ()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._health_cache: tuple[float, dict] = (0.0, {})
        self._agent_client_obj = None
        self._audio_dir = tempfile.mkdtemp(prefix='vas-webui-')
        self._voices_file = os.path.join(
            os.path.dirname(__file__), '..', 'assets', 'voices.json')
        self._custom_voices: dict[str, str] = {}
        self._voice_texts: dict[str, str] = {}
        self._default_voice: str = ''
        self._load_voices()

    # ── 音色库 ──

    def _load_voices(self) -> None:
        try:
            with open(self._voices_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self._custom_voices = data.get('voices', {}) or {}
            self._voice_texts = data.get('texts', {}) or {}
            self._default_voice = data.get('default', '') or ''
        except (OSError, ValueError):
            pass

    def _save_voices(self) -> None:
        os.makedirs(os.path.dirname(self._voices_file), exist_ok=True)
        with open(self._voices_file, 'w', encoding='utf-8') as f:
            json.dump({'voices': self._custom_voices,
                       'texts': self._voice_texts,
                       'default': self._default_voice}, f,
                      ensure_ascii=False, indent=2)

    def get_custom_voices(self) -> dict[str, str]:
        return dict(self._custom_voices)

    def get_default_voice(self) -> str:
        return self._default_voice

    def add_custom_voice(self, name: str, path: str, text: str = '') -> None:
        import shutil
        voices_dir = os.path.join(os.path.dirname(__file__), '..',
                                  'assets', 'voices')
        os.makedirs(voices_dir, exist_ok=True)
        ext = os.path.splitext(path)[1] or '.wav'
        safe_name = ''.join(c for c in name if c.isalnum() or c in '_-') or 'voice'
        dest = os.path.join(voices_dir, safe_name + ext)
        try:
            if os.path.abspath(path) != os.path.abspath(dest):
                shutil.copyfile(path, dest)
            path = dest
        except OSError:
            pass
        self._custom_voices[name] = path
        self._voice_texts[name] = (text or '').strip()
        self._save_voices()

    def remove_custom_voice(self, name: str) -> None:
        self._custom_voices.pop(name, None)
        self._voice_texts.pop(name, None)
        if self._default_voice == name:
            self._default_voice = ''
        self._save_voices()

    def set_default_voice(self, name: str) -> None:
        if name and name not in self._custom_voices:
            raise ValueError('音色不存在: %s' % name)
        self._default_voice = name
        self._save_voices()
        if name:
            prompt = self._custom_voices[name]
            text = self._voice_texts.get(name, '')
            os.environ['VAS_TTS_PROMPT_WAV'] = prompt
            os.environ['VOICE_COSYVOICE_PROMPT'] = prompt
            if text:
                os.environ['VAS_TTS_PROMPT_TEXT'] = text
            else:
                os.environ.pop('VAS_TTS_PROMPT_TEXT', None)
            self.config.tts.speaker = ''
            self._regen_wake_replies(prompt, text)
        else:
            os.environ.pop('VAS_TTS_PROMPT_WAV', None)
            os.environ.pop('VAS_TTS_PROMPT_TEXT', None)
            os.environ.pop('VOICE_COSYVOICE_PROMPT', None)
            self.config.tts.speaker = '中文女'

    @staticmethod
    def _verify_wav_loudness(wav: bytes, quiet_db: float = -6.0,
                             target_db: float = -1.5) -> tuple[bytes, float]:
        """校验 16bit PCM 音量；峰值过低时自动增益到 target_db。

        返回 (音频字节, 原始峰值 dBFS)；无法解析时返回 (原字节, -inf)。
        """
        import array
        try:
            with wave.open(io.BytesIO(wav), 'rb') as w:
                if w.getsampwidth() != 2 or w.getnframes() == 0:
                    return wav, -math.inf
                params = w.getparams()
                frames = w.readframes(w.getnframes())
            a = array.array('h')
            a.frombytes(frames)
            peak = max((abs(s) for s in a), default=0)
            if peak == 0:
                return wav, -math.inf
            peak_db = 20 * math.log10(peak / 32767.0)
            if peak_db >= quiet_db:
                return wav, peak_db
            gain = min((10 ** (target_db / 20) * 32767.0) / peak, 10.0)
            a = array.array('h', [max(-32767, min(32767, int(s * gain)))
                                  for s in a])
            out = io.BytesIO()
            with wave.open(out, 'wb') as w:
                w.setparams(params)
                w.writeframes(a.tobytes())
            return out.getvalue(), peak_db
        except Exception:  # noqa: BLE001
            return wav, -math.inf

    def _regen_wake_replies(self, prompt_wav: str, prompt_text: str = '') -> None:
        """后台用新音色重录唤醒应答，保持打招呼和正文音色一致。

        每条合成后做音量校验：峰值低于 -6dBFS 判定为「太小声」，
        自动增益到 -1.5dBFS 再落盘，并打日志便于排查。
        """
        def worker():
            try:
                wake_dir = os.path.join(os.path.dirname(__file__), '..',
                                        'assets', 'audio', 'wake')
                os.makedirs(wake_dir, exist_ok=True)
                texts = ['唉，在的', '在呢', '来了', '嗯哼',
                         '诶，你好', '在的在的', '听到啦']
                for t in texts:
                    try:
                        wav = self.synthesize(t, prompt_wav=prompt_wav,
                                              prompt_text=prompt_text)
                        if wav:
                            wav, peak_db = self._verify_wav_loudness(wav)
                            if peak_db == -math.inf:
                                sys.stderr.write(
                                    '[webui] 唤醒应答 %s: 无法解析音量\n' % t)
                            elif peak_db < -6.0:
                                sys.stderr.write(
                                    '[webui] 唤醒应答 %s: 峰值 %.1fdB 偏小，'
                                    '已自动增益\n' % (t, peak_db))
                            else:
                                sys.stderr.write(
                                    '[webui] 唤醒应答 %s: 峰值 %.1fdB\n'
                                    % (t, peak_db))
                            with open(os.path.join(
                                    wake_dir, 'wake_%s.wav' % t), 'wb') as f:
                                f.write(wav)
                    except Exception:  # noqa: BLE001
                        continue
            except Exception as e:  # noqa: BLE001
                sys.stderr.write('[webui] 唤醒应答重录失败: %s\n' % e)
        threading.Thread(target=worker, daemon=True).start()

    def get_tts_spks(self) -> dict:
        """音色列表：不加载模型。

        内置音色从配置读取（VAS_TTS_BUILTIN_VOICES），自定义音色读
        assets/voices.json。旧实现会在页面打开时加载 CosyVoice，占显存
        且拖慢首屏，这里彻底去掉。
        """
        builtin = os.environ.get('VAS_TTS_BUILTIN_VOICES', '')
        spks = [x.strip() for x in builtin.replace('，', ',').split(',')
                if x.strip()]
        if self.config.tts.speaker and self.config.tts.speaker not in spks:
            spks.insert(0, self.config.tts.speaker)
        return {'spks': spks, 'custom': dict(self._custom_voices),
                'texts': dict(self._voice_texts),
                'default': self._default_voice}

    # ── 合成试听 ──

    def _resolve_voice(self, voice: str = '') -> tuple[str, str]:
        """返回 (spk, 参考音频路径)。voice 为空时跟随默认音色。"""
        voice = (voice or self._default_voice or '').strip()
        if voice and voice in self._custom_voices:
            return '', self._custom_voices[voice]
        if voice:
            return voice, ''
        return '', ''

    def _qwen3(self):
        """返回可复用的 Qwen3 多卡池；URL 变化时重建。"""
        urls = [u.strip().rstrip('/') for u in (
            self.config.tts.qwen3_urls or [self.config.tts.qwen3_url])
            if u and u.strip()]
        with self.lock:
            if (self._qwen3_pool is None
                    or tuple(urls) != self._qwen3_pool_urls):
                self._qwen3_pool = (
                    Qwen3Pool(urls, timeout=30.0) if urls else None)
                self._qwen3_pool_urls = tuple(urls)
            return self._qwen3_pool

    def _synthesize_clip(self, text: str, voice: str = '',
                         prompt_override: str = '',
                         prompt_text_override: str = '') -> AudioClip | None:
        spk, prompt = self._resolve_voice(voice)
        prompt_text = self._voice_texts.get(
            voice or self._default_voice, '')
        if prompt_override:
            spk, prompt = '', prompt_override
            prompt_text = prompt_text_override
        elif prompt_text_override:
            prompt_text = prompt_text_override
        errors = []
        # 自定义参考音频 / 内置音色 / 无指定，分别选择更合适的首选后端
        if prompt:
            order = ('qwen3', 'cosyvoice')
        elif spk:
            order = ('cosyvoice', 'qwen3')
        else:
            order = ('qwen3', 'cosyvoice')
        for name in order:
            try:
                if name == 'qwen3':
                    pool = self._qwen3()
                    if pool is None:
                        continue
                    clip = pool.synthesize(text, ref_audio=prompt,
                                           ref_text=prompt_text)
                elif name == 'cosyvoice' and self.config.tts.url:
                    clip = CosyVoiceHTTP(
                        self.config.tts.url, spk or self.config.tts.speaker,
                        timeout=60.0).synthesize(text)
                else:
                    continue
                if clip is not None:
                    return clip
            except Exception as e:  # noqa: BLE001
                errors.append('%s: %s' % (name, str(e)[:80]))
        try:
            clip = EdgeTTS(self.config.tts.voice, timeout=30.0).synthesize(text)
            if clip is not None:
                return clip
        except Exception as e:  # noqa: BLE001
            errors.append('edge: %s' % str(e)[:80])
        sys.stderr.write('[webui] 试听合成失败: %s\n' % '; '.join(errors))
        return None

    def synthesize(self, text: str, spk: str = '',
                   prompt_wav: str = '', prompt_text: str = '') -> bytes:
        """兼容 MCP/旧调用：返回 WAV 字节。"""
        clip = self._synthesize_clip(
            text, spk, prompt_override=prompt_wav,
            prompt_text_override=prompt_text)
        if clip is None:
            return b''
        if clip.pcm:
            return _clip_to_wav(clip)
        if clip.path:
            try:
                with open(clip.path, 'rb') as f:
                    data = f.read()
                return data
            finally:
                clip.cleanup()
        return b''

    def preview(self, text: str, voice: str = '') -> tuple[bytes, str]:
        """返回 (音频字节, Content-Type)，供浏览器 <audio> 直接播放。"""
        clip = self._synthesize_clip(text, voice)
        if clip is None:
            return b'', 'application/octet-stream'
        if clip.pcm:
            return _clip_to_wav(clip), 'audio/wav'
        if clip.path:
            try:
                with open(clip.path, 'rb') as f:
                    data = f.read()
                ctype = 'audio/mpeg' if clip.path.lower().endswith('.mp3') \
                    else 'audio/wav'
                return data, ctype
            finally:
                clip.cleanup()
        return b'', 'application/octet-stream'

    # ── 接入 Agent / 会话 ──

    def _agent_client(self):
        if self.llm is not None:
            return self.llm
        if self._agent_client_obj is None:
            from .llm import OpenCodeCLI
            self._agent_client_obj = OpenCodeCLI(
                self.config.llm.cli_bin, self.config.llm.session,
                self.config.llm.nothink, self.config.llm.prompt_prefix,
                self.config.llm.think_variant, self.config.llm.agent,
                self.config.llm.voice_prefix)
        return self._agent_client_obj

    def _list_projects(self) -> list[dict]:
        """OpenCode 已知项目列表；后端不支持时返回空，不影响页面。"""
        try:
            client = self._agent_client()
            fn = getattr(client, 'list_projects', None)
            projects = fn() if fn else []
        except Exception:  # noqa: BLE001
            return []
        out, seen = [], set()
        for p in projects or []:
            if not isinstance(p, dict):
                continue
            d = (p.get('directory') or '').strip()
            if not d or d in seen:
                continue
            seen.add(d)
            out.append({'id': p.get('id') or '', 'directory': d})
        return out

    @staticmethod
    def _session_view(s: dict) -> dict:
        """把 OpenCode 会话对象整理成前端要的统一结构。"""
        s = s if isinstance(s, dict) else {}
        t = s.get('time') or {}
        return {
            'id': s.get('id'),
            'title': s.get('title') or '(无标题)',
            'agent': s.get('agent') or '',
            'model': (s.get('model') or {}).get('id') or '',
            'updated': t.get('updated') or t.get('created'),
            'busy': bool((t.get('busy') or 0) > (t.get('idle') or 0)),
            'directory': (s.get('location') or {}).get('directory') or '',
        }

    def get_agent_state(self, directory: str = '') -> dict[str, Any]:
        directory = (directory or '').strip() or os.getcwd()
        projects = self._list_projects()
        if not any(p.get('directory') == directory for p in projects):
            # 当前目录可能还没被 OpenCode 记录成项目，补进选项里
            projects = [{'id': '', 'directory': directory}] + projects
        try:
            client = self._agent_client()
            agents = client.list_agents(directory)
            sessions = client.list_sessions(limit=50, directory=directory)
            current_session = (getattr(client, 'session', '')
                               or self.config.llm.session)
            current_agent = (getattr(client, 'agent', '')
                             or self.config.llm.agent)
            info = next((s for s in sessions
                         if s.get('id') == current_session), None)
            if info is not None:
                info = self._session_view(info)
            elif current_session:
                # 绑定的会话可能属于其他项目，不在当前列表里，单独取
                getter = getattr(client, 'get_session', None)
                if getter is not None:
                    try:
                        raw = getter(current_session)
                        info = self._session_view(raw) if raw else None
                    except Exception:  # noqa: BLE001
                        info = None
            if not current_agent and info:
                current_agent = info.get('agent') or ''
            return {
                'ok': True,
                'directory': directory,
                'projects': projects,
                'agents': [{
                    'id': a.get('id'),
                    'name': a.get('name') or a.get('id'),
                    'description': a.get('description') or '',
                    'mode': a.get('mode') or 'primary',
                    'hidden': bool(a.get('hidden')),
                } for a in agents],
                'sessions': [self._session_view(s) for s in sessions],
                'current': {
                    'session': current_session,
                    'agent': current_agent,
                    'session_info': info,
                    'directory': (info or {}).get('directory') or '',
                },
            }
        except Exception as e:  # noqa: BLE001
            return {'ok': False, 'error': str(e)[:200],
                    'directory': directory, 'projects': projects,
                    'agents': [], 'sessions': [],
                    'current': {'session': self.config.llm.session,
                                'agent': self.config.llm.agent}}

    def select_agent_session(self, session: str, agent: str,
                             apply_agent: bool = True) -> dict:
        session = (session or '').strip()
        agent = (agent or '').strip()
        self.config.llm.session = session
        self.config.llm.agent = agent
        try:
            config_store.save_patch({'llm': {'session': session,
                                             'agent': agent}})
        except Exception:  # noqa: BLE001
            pass
        if self.llm is not None:
            self.llm.session = session
            self.llm.agent = agent
            self.llm._prompt_sent = False
        applied = False
        error = ''
        if apply_agent and session and agent:
            try:
                applied = bool(self._agent_client().switch_agent(session, agent))
            except Exception as e:  # noqa: BLE001
                error = str(e)[:160]
        return {'ok': not error, 'applied': applied,
                'session': session, 'agent': agent, 'error': error}

    def create_voice_session(self, agent: str = '', title: str = '',
                             directory: str = '') -> dict:
        agent = (agent or self.config.llm.agent or '').strip()
        directory = (directory or '').strip()
        try:
            session = self._agent_client().create_session(
                agent, title, directory)
        except Exception as e:  # noqa: BLE001
            return {'ok': False, 'error': str(e)[:160]}
        if not session:
            return {'ok': False, 'error': 'OpenCode 未返回新会话'}
        sid = session.get('id') or ''
        self.config.llm.session = sid
        self.config.llm.agent = agent or (session.get('agent') or '')
        try:
            config_store.save_patch({'llm': {
                'session': self.config.llm.session,
                'agent': self.config.llm.agent}})
        except Exception:  # noqa: BLE001
            pass
        if self.llm is not None:
            self.llm.session = sid
            self.llm.agent = self.config.llm.agent
            self.llm._prompt_sent = False
        return {'ok': True, 'session': session}

    # ── 配置 ──

    def get_config_dict(self) -> dict[str, Any]:
        return {
            'llm': {
                'prompt_prefix': self.config.llm.prompt_prefix,
                'voice_prefix': self.config.llm.voice_prefix,
                'cli_bin': self.config.llm.cli_bin,
                'session': self.config.llm.session,
                'agent': self.config.llm.agent,
                'nothink': self.config.llm.nothink,
                'timeout': self.config.llm.timeout,
            },
            'wake': {
                'backend': self.config.wake.backend,
                'wake_words': self.config.wake.wake_words,
                'barge_words': self.config.wake.barge_words,
                'barge_min_rms': self.config.wake.barge_min_rms,
                'active_sec': self.config.wake.active_sec,
            },
            'asr': {
                'backend': self.config.asr.backend,
                'device': self.config.asr.device,
                'language': self.config.asr.language,
                'sensevoice_model': self.config.asr.sensevoice_model,
                'whisper_model': self.config.asr.whisper_model,
                'fallback': self.config.asr.fallback,
            },
            'tts': {
                'backend': self.config.tts.backend,
                'priority': self.config.tts.priority,
                'url': self.config.tts.url,
                'qwen3_url': self.config.tts.qwen3_url,
                'qwen3_urls': self.config.tts.qwen3_urls,
                'voice': self.config.tts.voice,
                'devices': list(self.config.tts.devices),
                'speaker': self.config.tts.speaker,
                'stream': self.config.tts.stream,
                'max_q': self.config.tts.max_q,
            },
            'seg': {
                'seg_chars': self.config.seg.seg_chars,
                'first_max': self.config.seg.first_max,
                'prefetch': self.config.seg.prefetch,
                'max_read': self.config.seg.max_read,
            },
            'audio': {
                'frame_ms': self.config.audio.frame_ms,
                'silence_sec': self.config.audio.silence_sec,
                'onset_rms': self.config.audio.onset_rms,
            },
            'runtime': {
                'hardware': self.config.runtime.hardware,
                'tuning': self.config.runtime.tuning,
                'tts_order': self.config.runtime.tts_order,
                'preload': self.config.runtime.preload,
                'config_file': config_store.config_path(),
            },
        }

    def set_mic_gate(self, value: float) -> dict[str, Any]:
        """设置讲话门限（audio.onset_rms）：写配置 + 热应用。

        VAD.rms_gate 每帧读取，改实例属性即刻生效，无需重启；
        同时持久化到配置文件，重启后保持。
        """
        value = max(100.0, min(20000.0, round(float(value))))
        self.config.audio.onset_rms = value
        if self.vad is not None:
            self.vad.rms_gate = value
        config_store.save_patch({'audio': {'onset_rms': value}})
        return {'ok': True, 'value': value}

    def set_barge_gate(self, value: float) -> dict[str, Any]:
        """设置打断音量门限（wake.barge_min_rms）：写配置 + 热应用。

        barge_monitor 每帧从 cfg 读 gate_rms，改 config 对象即刻生效。
        """
        value = max(0.0, min(32767.0, round(float(value))))
        self.config.wake.barge_min_rms = value
        config_store.save_patch({'wake': {'barge_min_rms': value}})
        return {'ok': True, 'value': value}

    def get_defaults_dict(self) -> dict[str, Any]:
        """代码默认配置（不走环境变量/配置文件），供「恢复默认」使用。

        直接实例化 dataclass 拿纯默认值，字段结构与 get_config_dict 对齐。
        """
        from .config import (ASRConfig, AudioConfig, LLMConfig,
                             TTSConfig, WakeConfig)
        # 注意：default_factory 字段（wake_words 等）没有类属性，
        # 必须实例化后取值
        llm, wake = LLMConfig(), WakeConfig()
        asr, audio = ASRConfig(), AudioConfig()
        tts = TTSConfig()
        return {
            'llm': {
                'prompt_prefix': llm.prompt_prefix,
                'voice_prefix': llm.voice_prefix,
                'timeout': llm.timeout,
            },
            'wake': {
                'active_sec': wake.active_sec,
                'wake_words': list(wake.wake_words),
                'barge_words': list(wake.barge_words),
                'barge_min_rms': wake.barge_min_rms,
            },
            'asr': {
                'backend': asr.backend,
                'device': asr.device,
            },
            'audio': {
                'silence_sec': audio.silence_sec,
            },
            'tts': {
                'backend': tts.backend,
                'priority': tts.priority,
                'url': tts.url,
                'qwen3_url': tts.qwen3_url,
                'qwen3_urls': list(tts.qwen3_urls),
                'devices': list(tts.devices),
            },
        }

    def _apply_live(self, section: str, data: dict) -> None:
        target = getattr(self.config, section, None)
        if target is None:
            return
        for key, value in data.items():
            if hasattr(target, key):
                setattr(target, key, value)
                # VAD 持有 rms_gate 副本：经 /api/config 改 onset_rms 也要同步
                if (section == 'audio' and key == 'onset_rms'
                        and self.vad is not None):
                    self.vad.rms_gate = value
                # 运行中的 LLM 客户端持有前缀副本：改了即刻生效
                if (section == 'llm' and key == 'voice_prefix'):
                    if self.llm is not None:
                        self.llm.voice_prefix = value
                    if self._agent_client_obj is not None:
                        self._agent_client_obj.voice_prefix = value
        # 设置页的系统提示词改动 → 同步进 voice agent 文件（OpenCode 热加载）
        if section == 'llm' and 'prompt_prefix' in data:
            self._sync_voice_agent(data['prompt_prefix'])

    # voice agent 文件路径（测试可覆盖）
    VOICE_AGENT_PATH = '~/.config/opencode/agents/voice.md'

    def _sync_voice_agent(self, prompt: str) -> None:
        """把系统提示词写进 voice agent 的正文（保留 frontmatter）。

        设置页的「系统提示词」框是唯一编辑入口；agent 文件是实际生效的
        载体（每条消息都带）。agent 文件不存在时不创建（用户可能没装
        自定义 agent）。
        """
        path = os.path.expanduser(self.VOICE_AGENT_PATH)
        try:
            with open(path, encoding='utf-8') as f:
                content = f.read()
        except OSError:
            return
        m = re.match(r'\A---\n.*?\n---\n', content, re.S)
        head = m.group(0) if m else ''
        body = (prompt or '').strip()
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(head + (body + '\n' if body else ''))
        except OSError:
            pass

    def update_config(self, section: str, data: dict) -> dict:
        """更新一段配置：先写文件，再热更新内存对象。"""
        clean = {k: v for k, v in (data or {}).items()
                 if k in config_store.ALLOWED.get(section, set())}
        if not clean:
            return {'ok': False, 'error': '没有可更新的字段'}
        config_store.save_patch({section: clean})
        self._apply_live(section, clean)
        return {'ok': True, 'section': section,
                'restart_required': section in ('wake', 'asr', 'tts')}

    def update_config_bulk(self, patch: dict) -> dict:
        clean: dict[str, dict] = {}
        for section, values in (patch or {}).items():
            if section not in config_store.ALLOWED or not isinstance(values, dict):
                continue
            allowed = {k: v for k, v in values.items()
                       if k in config_store.ALLOWED[section]}
            if allowed:
                clean[section] = allowed
        if not clean:
            return {'ok': False, 'error': '没有可更新的字段'}
        config_store.save_patch(clean)
        for section, values in clean.items():
            self._apply_live(section, values)
        return {'ok': True, 'restart_required': True}

    # ── 状态 ──

    def _health(self) -> dict:
        now = time.time()
        ts, cached = self._health_cache
        if now - ts < 10.0:
            return cached
        services: dict[str, Any] = dict(self.state.services)
        services['webui'] = {'online': True, 'port': self.port}
        if self.synth is not None:
            try:
                services['tts'] = self.synth.health()
            except Exception as e:  # noqa: BLE001
                services['tts'] = {'error': str(e)[:120]}
        else:
            services['tts'] = {
                'qwen3': Qwen3HTTP(self.config.tts.qwen3_url).health()
                if self.config.tts.qwen3_url else {'online': False},
                'cosyvoice': CosyVoiceHTTP(self.config.tts.url).health()
                if self.config.tts.url else {'online': False},
            }
        self._health_cache = (now, services)
        self.state.set_services(services)
        return services

    def get_status(self) -> dict[str, Any]:
        return {
            'pid': os.getpid(),
            'port': self.port,
            'config_file': config_store.config_path(),
            'hardware': self.config.runtime.hardware,
            'tuning': self.config.runtime.tuning,
            'tts_order': self.config.runtime.tts_order,
            'preload': self.preload_report,
            'services': self._health(),
            'state': self.state.snapshot(),
        }

    def _render_page(self) -> str:
        return _PAGE

    def get_logs(self, lines: int = 120) -> str:
        path = os.environ.get(
            'VAS_LOG_FILE',
            os.path.join(os.path.dirname(os.path.dirname(__file__)),
                         'vas-auto.log'))
        try:
            with open(path, encoding='utf-8', errors='replace') as f:
                return ''.join(f.readlines()[-max(1, min(lines, 500)):])
        except OSError:
            return '(日志文件不存在)'

    def get_monitor(self, turn_limit: int = 60) -> dict:
        """监控页数据：系统实时采样 + 麦克风音量历史 + 每轮延迟。"""
        data: dict[str, Any] = {'ts': time.time(),
                                'system': self.sampler.sample()}
        if self.mic is not None:
            data['mic_rms'] = round(self.mic.last_rms, 4)
            data['mic_levels'] = self.mic.level_history(30.0)
        else:
            data['mic_rms'] = 0.0
            data['mic_levels'] = []
        data['mic_gate'] = self.config.audio.onset_rms
        data['barge_gate'] = self.config.wake.barge_min_rms
        data['turns'] = self.state.recent_turns(turn_limit)
        return data

    # ── 启动/停止 ──

    def start(self) -> None:
        if self._server is not None:
            return
        handler = lambda *args: Handler(*args, ui=self)  # noqa: E731
        self._server = ThreadingHTTPServer(('127.0.0.1', self.port), handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)
        self._thread.start()
        print('🌐 管理页面: http://127.0.0.1:%d' % self.port)

    def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
            server.server_close()

    # 保留旧接口：显式需要本地 CosyVoice 时才加载，页面不再自动调用
    def _load_tts_model(self):
        with self.lock:
            from .tts.cosyvoice import CosyVoiceLocal
            if not hasattr(self, '_local_tts'):
                self._local_tts = CosyVoiceLocal(
                    self.config.tts.model_dir, self.config.tts.speaker)
                self._local_tts.warmup()
            return self._local_tts


class Handler(BaseHTTPRequestHandler):
    """HTTP 请求处理。"""

    protocol_version = 'HTTP/1.1'

    def __init__(self, *args, ui: WebUI = None):
        self.ui = ui
        super().__init__(*args)

    def log_message(self, fmt, *args):
        pass

    def _send(self, body: bytes, ctype: str = 'application/octet-stream',
              status: int = 200) -> None:
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = 200) -> None:
        self._send(json.dumps(data, ensure_ascii=False).encode('utf-8'),
                   'application/json; charset=utf-8', status)

    def _html(self, html: str) -> None:
        self._send(html.encode('utf-8'), 'text/html; charset=utf-8')

    def _body(self) -> dict:
        n = int(self.headers.get('Content-Length', 0) or 0)
        if n <= 0:
            return {}
        try:
            obj = json.loads(self.rfile.read(n) or b'{}')
            return obj if isinstance(obj, dict) else {}
        except ValueError:
            return {}

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        if parsed.path == '/':
            self._html(self.ui._render_page())
        elif parsed.path in ('/healthz', '/api/health'):
            self._json({'ok': True, 'pid': os.getpid()})
        elif parsed.path == '/api/state':
            self._json(self.ui.get_status())
        elif parsed.path == '/api/config':
            self._json(self.ui.get_config_dict())
        elif parsed.path == '/api/config/defaults':
            self._json(self.ui.get_defaults_dict())
        elif parsed.path == '/api/status':
            self._json(self.ui.get_status())
        elif parsed.path == '/api/agent/state':
            self._json(self.ui.get_agent_state(
                (qs.get('directory') or [''])[0]))
        elif parsed.path == '/api/transcript':
            self._json(self.ui.state.recent_turns(
                int(qs.get('limit', ['50'])[0] or 50)))
        elif parsed.path == '/api/events':
            self._json(self.ui.state.recent_events(
                int(qs.get('limit', ['50'])[0] or 50)))
        elif parsed.path == '/api/monitor':
            self._json(self.ui.get_monitor())
        elif parsed.path == '/api/tts/spks':
            self._json(self.ui.get_tts_spks())
        elif parsed.path == '/api/tts/default':
            self._json({'default': self.ui.get_default_voice()})
        elif parsed.path == '/api/tts/models':
            # 各 TTS 后端的模型下载情况（供设置页「变更提示」展示）
            qdir = os.path.expanduser(
                os.environ.get('QWEN3_TTS_MODEL',
                               '~/models/Qwen3-TTS-0.6B-Base'))
            self._json({
                'qwen3': {'downloaded': os.path.isdir(qdir), 'size': '2.4G'},
                'cosyvoice': {'downloaded':
                              os.path.isdir(self.ui.config.tts.model_dir),
                              'size': '5.4G'},
                'edge': {'downloaded': True, 'size': '0'},
            })
        elif parsed.path == '/api/tts/download':
            self._json(_dl_status(self.ui.config))
        elif parsed.path == '/api/tts/synthesize':
            text = qs.get('text', [''])[0]
            voice = qs.get('voice', qs.get('spk', ['']))[0]
            if not text:
                self._json({'error': 'text 不能为空'}, 400)
                return
            try:
                data, ctype = self.ui.preview(text, voice)
                self._send(data, ctype)
            except Exception as e:  # noqa: BLE001
                self._json({'error': str(e)}, 500)
        elif parsed.path == '/api/logs':
            lines = int(qs.get('lines', ['120'])[0] or 120)
            self._json({'text': self.ui.get_logs(lines)})
        elif parsed.path == '/api/autostart':
            supported = shutil.which('systemctl') is not None
            enabled = False
            if supported:
                r = subprocess.run(
                    ['systemctl', '--user', 'is-enabled', 'vas.service'],
                    capture_output=True, text=True, timeout=5)
                enabled = r.stdout.strip() == 'enabled'
            self._json({'supported': supported, 'enabled': enabled})
        else:
            self._json({'error': 'not found'}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == '/api/config':
            data = self._body()
            if 'patch' in data and isinstance(data['patch'], dict):
                self._json(self.ui.update_config_bulk(data['patch']))
            else:
                section = data.get('section', '')
                self._json(self.ui.update_config(section, data))
        elif parsed.path == '/api/mic_gate':
            data = self._body()
            try:
                value = float(data.get('value'))
            except (TypeError, ValueError):
                self._json({'error': 'value 无效'}, 400)
                return
            self._json(self.ui.set_mic_gate(value))
        elif parsed.path == '/api/barge_gate':
            data = self._body()
            try:
                value = float(data.get('value'))
            except (TypeError, ValueError):
                self._json({'error': 'value 无效'}, 400)
                return
            self._json(self.ui.set_barge_gate(value))
        elif parsed.path == '/api/agent/select':
            data = self._body()
            self._json(self.ui.select_agent_session(
                data.get('session') or '', data.get('agent') or '',
                bool(data.get('apply_agent', True))))
        elif parsed.path == '/api/agent/new':
            data = self._body()
            self._json(self.ui.create_voice_session(
                data.get('agent') or '', data.get('title') or '',
                data.get('directory') or ''))
        elif parsed.path == '/api/tts/save_voice':
            data = self._body()
            name = (data.get('name') or '').strip()
            path = data.get('path') or ''
            if not name or not path or not os.path.isfile(path):
                self._json({'error': '名称或文件无效'}, 400)
                return
            self.ui.add_custom_voice(name, path, data.get('text') or '')
            self._json({'ok': True})
        elif parsed.path == '/api/tts/set_default':
            data = self._body()
            try:
                self.ui.set_default_voice((data.get('name') or '').strip())
                self._json({'ok': True,
                           'default': self.ui.get_default_voice()})
            except ValueError as e:
                self._json({'error': str(e)}, 400)
        elif parsed.path == '/api/tts/delete_voice':
            data = self._body()
            self.ui.remove_custom_voice((data.get('name') or '').strip())
            self._json({'ok': True})
        elif parsed.path == '/api/tts/upload':
            # JSON base64 上传，避免依赖已移除的 cgi 模块
            data = self._body()
            raw = data.get('data') or ''
            filename = os.path.basename(data.get('filename') or 'voice.wav')
            try:
                blob = base64.b64decode(raw.split(',', 1)[-1])
            except (ValueError, TypeError):
                self._json({'error': '无效的 base64 数据'}, 400)
                return
            path = os.path.join(self.ui._audio_dir, filename)
            with open(path, 'wb') as f:
                f.write(blob)
            self._json({'ok': True, 'path': path})
        elif parsed.path == '/api/history/clear':
            self.ui.state.clear()
            self._json({'ok': True})
        elif parsed.path == '/api/autostart':
            data = self._body()
            if shutil.which('systemctl') is None:
                self._json({'error': 'systemctl 不可用，无法设置开机自启'}, 500)
                return
            on = bool(data.get('enabled'))
            r = subprocess.run(
                ['systemctl', '--user', 'enable' if on else 'disable',
                 'vas.service'],
                capture_output=True, text=True, timeout=10)
            if r.returncode != 0:
                self._json({'error': (r.stderr or r.stdout).strip()
                            or 'systemctl 执行失败'}, 500)
                return
            self._json({'ok': True, 'enabled': on})
        elif parsed.path == '/api/tts/download':
            data = self._body()
            backend = (data.get('backend') or '').strip().lower()
            if backend not in TTS_MODEL_SPECS:
                self._json({'error': '不支持的模型：%s' % backend}, 400)
                return
            with _DL_LOCK:
                if _DL['state'] == 'downloading':
                    self._json({'error': '已有下载任务在跑：%s'
                                % _DL['backend']}, 409)
                    return
                _DL.update({'backend': backend, 'state': 'downloading',
                            'error': ''})
            threading.Thread(
                target=_dl_worker, args=(backend, self.ui.config),
                daemon=True).start()
            self._json({'ok': True, 'state': 'downloading'})
        elif parsed.path == '/api/restart':
            # 一键重启：延迟 0.8s 执行，保证响应先发回浏览器
            if shutil.which('systemctl') is None:
                self._json({'error': 'systemctl 不可用，无法自动重启'}, 500)
                return
            chk = subprocess.run(
                ['systemctl', '--user', 'cat', 'vas.service'],
                capture_output=True, text=True, timeout=5)
            if chk.returncode != 0:
                self._json({'error': '未找到 vas.service，需要 systemd 部署'},
                           500)
                return
            threading.Timer(0.8, lambda: subprocess.run(
                ['systemctl', '--user', 'restart', 'vas.service'])).start()
            self._json({'ok': True, 'restarting': True})
        else:
            self._json({'error': 'not found'}, 404)

    def _render_page(self) -> str:
        return _PAGE


_PAGE = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>灵 · 控制台</title>
<script>
  // 主题在首屏绘制前定下：本地保存的选择优先，否则跟随系统（与 Strata 页面一致）
  try {
    const t = localStorage.getItem("vas.theme") ||
      (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.dataset.theme = t;
  } catch (e) {}
</script>
<style>
/* ── 设计令牌：取自 Strata UI kit（tokens.css），浅色默认，深色经 [data-theme="dark"] ── */
:root{
  --st-font:system-ui,-apple-system,"Segoe UI",Roboto,"PingFang SC","Noto Sans SC","Microsoft YaHei",sans-serif;
  --st-font-mono:ui-monospace,"SF Mono","Cascadia Code",Consolas,"Liberation Mono",monospace;
  --st-fs-xs:12px;--st-fs-sm:13px;--st-fs-md:14px;--st-fs-base:16px;--st-fs-lg:18px;--st-fs-stat:32px;
  --st-fw-medium:500;--st-fw-bold:700;--st-fw-black:900;
  --st-s-3:12px;--st-s-4:16px;--st-s-5:20px;--st-s-6:24px;
  --st-r-sm:8px;--st-r-md:14px;--st-r-lg:20px;--st-r-pill:9999px;
  --st-ease:cubic-bezier(.2,.7,.2,1);--st-dur:160ms;

  --st-bg:#f9fafb;
  --st-surface:#ffffff;
  --st-surface-2:#f7f7f7;
  --st-line:#dee5ee;
  --st-line-soft:#eeeeee;
  --st-ink:#221e1f;
  --st-ink-soft:#303030;
  --st-ink-muted:#6f6f6f;

  --st-accent:#10b981;
  /* logo 专用：青绿之间（teal），比翠绿沉稳 */
  --st-logo:#14b8a6;
  --st-accent-hover:#0c8a60;
  --st-accent-ink:#ffffff;
  --st-accent-tint:#ecfdf5;
  --st-accent-text:#0c8a60;
  --st-focus:#405de6;

  --st-info:#0f97ff;--st-info-tint:#e8f4ff;--st-info-text:#0668c2;
  --st-warn:#e39b0b;--st-warn-tint:#fff6e0;--st-warn-text:#8a5a00;
  --st-danger:#e0283f;--st-danger-tint:#fdecee;--st-danger-text:#b01a2e;

  --st-code-bg:#1b1f23;--st-code-ink:#e6e9ec;

  --st-chart-grid:rgba(15,23,42,.08);
  --st-chart-handle-bg:rgba(255,255,255,.92);

  --st-sh-card:0 18px 7px rgba(0,0,0,.01),0 10px 6px rgba(0,0,0,.02),0 4px 4px rgba(0,0,0,.03),0 1px 2px rgba(0,0,0,.04);
  --st-sh-pop:0 10px 40px rgba(15,23,42,.08),0 1px 3px rgba(15,23,42,.06);
  color-scheme:light;

  /* 兼容别名：页面内联样式仍用旧变量名 */
  --bg:var(--st-bg);--text:var(--st-ink);--muted:var(--st-ink-muted);
  --accent:var(--st-accent);--ok:var(--st-accent);--warn:var(--st-warn);--err:var(--st-danger);
}
[data-theme="dark"]{
  --st-bg:#0e1113;
  --st-surface:#161a1d;
  --st-surface-2:#1d2226;
  --st-line:#2a3036;
  --st-line-soft:#22272c;
  --st-ink:#eef1f3;
  --st-ink-soft:#c7cdd3;
  --st-ink-muted:#8e979f;

  --st-accent:#34d399;
  --st-logo:#2dd4bf;
  --st-accent-hover:#4ade80;
  --st-accent-ink:#052e20;
  --st-accent-tint:rgba(52,211,153,.12);
  --st-accent-text:#4ade80;
  --st-focus:#7b93ff;

  --st-info:#3aa9ff;--st-info-tint:rgba(58,169,255,.12);--st-info-text:#7cc4ff;
  --st-warn:#f5b53d;--st-warn-tint:rgba(245,181,61,.12);--st-warn-text:#f8c96a;
  --st-danger:#ff5a6e;--st-danger-tint:rgba(255,90,110,.12);--st-danger-text:#ff8a98;

  --st-code-bg:#0a0c0e;--st-code-ink:#e6e9ec;

  --st-chart-grid:rgba(255,255,255,.08);
  --st-chart-handle-bg:rgba(10,14,26,.88);

  --st-sh-card:0 1px 2px rgba(0,0,0,.4);
  --st-sh-pop:0 16px 48px rgba(0,0,0,.55),0 1px 3px rgba(0,0,0,.4);
  color-scheme:dark;
}
*,*::before,*::after{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;color:var(--st-ink);min-height:100vh;background:var(--st-bg);
  font:400 var(--st-fs-md)/1.65 var(--st-font);
  -webkit-font-smoothing:antialiased;
}
a{color:var(--st-accent-text);text-decoration:none}
a:hover{text-decoration:underline}
:focus-visible{outline:2px solid var(--st-focus);outline-offset:2px}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-thumb{background:var(--st-line);border-radius:8px;border:2px solid transparent;background-clip:content-box}
::-webkit-scrollbar-thumb:hover{background:var(--st-ink-muted);background-clip:content-box}
::-webkit-scrollbar-track{background:transparent}
/* ── 页头（Strata st-header）── */
.st-header{display:flex;align-items:center;gap:var(--st-s-4);min-height:60px;padding:10px var(--st-s-6);background:var(--st-surface);border-bottom:1px solid var(--st-line);flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:8px;font-weight:900;font-size:var(--st-fs-lg);letter-spacing:-.01em;white-space:nowrap}
.brand .logo{width:35px;height:35px;display:block;flex:none;filter:drop-shadow(0 2px 6px color-mix(in srgb, var(--st-logo) 35%, transparent))}
.brand-sub{font-weight:500;font-size:var(--st-fs-sm);color:var(--st-ink-muted);letter-spacing:.12em}
.st-header__spacer{flex:1}
.st-pill{display:inline-flex;align-items:center;gap:8px;height:30px;padding:0 12px;border-radius:var(--st-r-pill);border:1px solid var(--st-line);background:var(--st-surface-2);font-size:var(--st-fs-sm);font-weight:500;color:var(--st-ink-soft);font-variant-numeric:tabular-nums;white-space:nowrap}
.st-pill__dot{width:8px;height:8px;border-radius:50%;background:var(--st-ink-muted);flex:none}
.st-pill__dot.dot--ok{background:var(--st-accent);box-shadow:0 0 0 4px var(--st-accent-tint)}
.st-pill__dot.dot--err{background:var(--st-danger);box-shadow:0 0 0 4px var(--st-danger-tint)}
.st-pill__dot.dot--warn{background:var(--st-warn)}
.st-btn--icon{width:36px;height:36px;padding:0;border:0;border-radius:10px;background:transparent;color:var(--st-ink-muted);cursor:pointer;display:inline-flex;align-items:center;justify-content:center;box-shadow:none;transition:background var(--st-dur)}
.st-btn--icon:hover{background:var(--st-surface-2);color:var(--st-ink)}
.st-btn--lang{height:30px;padding:0 12px;border:1px solid var(--st-line);border-radius:var(--st-r-pill);background:var(--st-surface-2);color:var(--st-ink-soft);cursor:pointer;font:700 12px/1 var(--st-font);box-shadow:none;transition:background var(--st-dur),color var(--st-dur),border-color var(--st-dur);display:inline-flex;align-items:center;justify-content:center;letter-spacing:.02em}
.st-btn--lang:hover{background:var(--st-accent-tint);color:var(--st-accent-text);border-color:var(--st-accent)}
.icon-sun{display:none}
[data-theme="dark"] .icon-moon{display:none}
[data-theme="dark"] .icon-sun{display:block}
/* ── 标签条 + 硬件信息 ── */
.st-subbar{display:flex;align-items:center;gap:var(--st-s-4);max-width:1240px;margin:0 auto;padding:14px 24px 0;flex-wrap:wrap}
.st-tabs{display:inline-flex;gap:4px;padding:4px;background:var(--st-surface-2);border:1px solid var(--st-line);border-radius:var(--st-r-md);flex-wrap:wrap}
.st-tab{display:inline-flex;align-items:center;height:36px;padding:0 14px;border:0;border-radius:10px;background:transparent;box-shadow:none;color:var(--st-ink-muted);cursor:pointer;font:500 var(--st-fs-md)/1 var(--st-font);transition:color var(--st-dur)}
.st-tab:hover{color:var(--st-ink);background:transparent}
.st-tab.active{background:var(--st-surface);color:var(--st-ink);font-weight:700;box-shadow:var(--st-sh-card)}
.hwbar{color:var(--st-ink-muted);font-size:var(--st-fs-xs);flex:1;min-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:right}
main{max-width:1240px;margin:0 auto;padding:16px 24px 70px}
/* ── 卡片与网格 ── */
section{animation:rise .28s ease both}
@keyframes rise{from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:none}}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:16px}
.card{background:var(--st-surface);border:1px solid var(--st-line);border-radius:var(--st-r-lg);box-shadow:var(--st-sh-card);padding:var(--st-s-5);min-width:0}
.card h2{font-size:var(--st-fs-base);font-weight:var(--st-fw-bold);color:var(--st-ink);margin:0 0 14px;display:flex;align-items:center;gap:8px}
.span-4{grid-column:span 4}.span-5{grid-column:span 5}.span-6{grid-column:span 6}.span-7{grid-column:span 7}.span-8{grid-column:span 8}.span-12{grid-column:span 12}
@media(max-width:900px){.span-4,.span-5,.span-6,.span-7,.span-8{grid-column:span 12}}
/* ── 指标 / 键值行 / 徽章 ── */
.metric{font-size:var(--st-fs-stat);font-weight:var(--st-fw-black);line-height:1;letter-spacing:-.01em;font-variant-numeric:tabular-nums;display:inline-block;color:var(--st-ink)}
.metric small{font-size:var(--st-fs-md);color:var(--st-ink-muted);font-weight:var(--st-fw-medium);margin-left:6px}
/* Strata 风格指标卡（系统实时） */
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:var(--st-s-3)}
.st-metric{display:flex;flex-direction:column;gap:8px;background:var(--st-surface-2);border:1px solid var(--st-line);border-radius:var(--st-r-md);padding:12px 14px;min-width:0}
.st-metric__label{font-size:var(--st-fs-xs);font-weight:500;color:var(--st-ink-muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.st-metric__value{font-weight:900;font-size:26px;line-height:1;letter-spacing:-.01em;font-variant-numeric:tabular-nums;color:var(--st-ink)}
.st-metric__value small{font-size:var(--st-fs-sm);font-weight:500;color:var(--st-ink-muted);margin-left:4px}
.st-metric__sub{font-size:var(--st-fs-xs);color:var(--st-ink-muted);font-variant-numeric:tabular-nums;min-height:1em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.st-metric__spark{display:block;width:100%;height:28px;color:var(--st-accent);overflow:visible}
.st-metric__spark[data-tone="warn"]{color:var(--st-warn)}
.st-metric__spark[data-tone="info"]{color:var(--st-info)}
.kv{display:flex;justify-content:space-between;gap:12px;padding:6px 0;border-bottom:1px solid var(--st-line-soft)}
.kv:last-child{border-bottom:0}
.kv span:first-child{color:var(--st-ink-muted)}
.kv span:last-child{text-align:right;word-break:break-all;font-variant-numeric:tabular-nums;color:var(--st-ink-soft)}
.badge{display:inline-flex;align-items:center;gap:6px;height:24px;padding:0 10px;border-radius:var(--st-r-pill);font-size:var(--st-fs-xs);font-weight:700;background:var(--st-surface-2);color:var(--st-ink-muted);border:1px solid var(--st-line);vertical-align:middle}
.badge::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.badge.ok{background:var(--st-accent-tint);color:var(--st-accent-text);border-color:transparent}
.badge.err{background:var(--st-danger-tint);color:var(--st-danger-text);border-color:transparent}
.badge.warn{background:var(--st-warn-tint);color:var(--st-warn-text);border-color:transparent}
/* ── 表单 ── */
.scroll{max-height:430px;overflow:auto;padding-right:6px}
label{display:block;color:var(--st-ink-soft);font-size:var(--st-fs-sm);font-weight:var(--st-fw-medium);margin:14px 0 6px}
input,textarea,select{width:100%;background:var(--st-surface);border:1.5px solid var(--st-line);color:var(--st-ink);border-radius:var(--st-r-md);height:44px;padding:0 14px;font:400 var(--st-fs-md) var(--st-font);outline:none;transition:border-color var(--st-dur),box-shadow var(--st-dur)}
input:focus,textarea:focus,select:focus{border-color:var(--st-focus);box-shadow:0 0 0 3px color-mix(in srgb,var(--st-focus) 20%,transparent)}
select option{background:var(--st-surface);color:var(--st-ink)}
textarea{height:auto;min-height:92px;padding:10px 14px;resize:vertical;line-height:1.55}
input[type="file"]{height:auto;padding:9px 12px;font-size:var(--st-fs-sm)}
/* ── 按钮（主=翡翠绿，ghost=描边，danger=红调）── */
button{display:inline-flex;align-items:center;justify-content:center;gap:8px;min-height:42px;padding:0 18px;border:0;border-radius:var(--st-r-md);background:var(--st-accent);color:var(--st-accent-ink);cursor:pointer;font:700 var(--st-fs-md)/1 var(--st-font);box-shadow:0 6px 16px rgba(16,185,129,.24),inset 0 1px 0 rgba(255,255,255,.18);transition:background var(--st-dur),transform 120ms}
button:hover{background:var(--st-accent-hover)}
button:active{transform:translateY(1px)}
button:disabled{opacity:.45;cursor:not-allowed}
button.ghost{background:transparent;color:var(--st-ink);border:1.5px solid var(--st-line);box-shadow:none}
button.ghost:hover{background:var(--st-surface-2)}
button.danger{background:var(--st-danger-tint);color:var(--st-danger-text);box-shadow:none}
button.danger:hover{filter:brightness(.97)}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.voice{display:flex;align-items:center;gap:10px;padding:8px 12px;border:1px solid var(--st-line);border-radius:var(--st-r-md);background:var(--st-surface-2);margin:8px 0;transition:border-color var(--st-dur)}
.voice:hover{border-color:var(--st-accent)}
.voice .name{font-weight:600;flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.voice .path{color:var(--st-ink-muted);font-size:var(--st-fs-xs);max-width:45%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.voice button{min-height:32px;padding:0 12px;font-size:var(--st-fs-sm)}
/* ── 提示浮层 / 表格 / 代码 ── */
.toast{position:fixed;right:20px;bottom:20px;background:var(--st-surface);border:1px solid var(--st-line);color:var(--st-ink-soft);padding:14px 16px;border-radius:var(--st-r-md);opacity:0;transform:translateY(10px);transition:.25s var(--st-ease);pointer-events:none;z-index:50;box-shadow:var(--st-sh-pop);font-size:var(--st-fs-md);max-width:420px}
.toast.show{opacity:1;transform:translateY(0)}
table{width:100%;border-collapse:collapse;font-size:var(--st-fs-md);font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:10px 12px}
td{border-bottom:1px solid var(--st-line-soft);color:var(--st-ink-soft)}
th{color:var(--st-ink-muted);font-weight:500;text-transform:uppercase;letter-spacing:.04em;font-size:var(--st-fs-xs);border-bottom:1px solid var(--st-line)}
tbody tr{transition:background .15s}
tbody tr:hover{background:var(--st-surface-2)}
pre{white-space:pre-wrap;word-break:break-word;background:var(--st-code-bg);border:0;border-radius:var(--st-r-md);padding:14px;max-height:360px;overflow:auto;color:var(--st-code-ink);font:400 13px/1.7 var(--st-font-mono);margin:0}
.hidden{display:none}
/* TTS 设备多选：青色主题卡片式勾选 */
.dev-chips{display:flex;gap:10px;flex-wrap:wrap;margin-top:6px}
.dev-chip{position:relative;display:flex;align-items:center;gap:9px;padding:9px 14px;border:1.5px solid var(--st-line);border-radius:var(--st-r-md);cursor:pointer;background:var(--st-surface);transition:border-color .15s,background .15s,box-shadow .15s;user-select:none}
.dev-chip input{position:absolute;opacity:0;pointer-events:none}
.dev-chip .tick{width:17px;height:17px;border-radius:5px;border:1.5px solid var(--st-line);display:flex;align-items:center;justify-content:center;transition:all .15s;flex:none;background:var(--st-surface)}
.dev-chip .tick::after{content:"";width:9px;height:5px;border-left:2px solid #fff;border-bottom:2px solid #fff;transform:rotate(-45deg) translateY(-1px);opacity:0;transition:opacity .15s}
.dev-chip:hover{border-color:var(--st-logo)}
.dev-chip:has(input:checked){border-color:var(--st-logo);background:color-mix(in srgb,var(--st-logo) 9%,var(--st-surface));box-shadow:0 0 0 1px var(--st-logo) inset}
.dev-chip:has(input:checked) .tick{background:var(--st-logo);border-color:var(--st-logo)}
.dev-chip:has(input:checked) .tick::after{opacity:1}
.dev-chip .dev-name{font-size:var(--st-fs-md);font-weight:600;color:var(--st-ink)}
.dev-chip .dev-meta{font-size:var(--st-fs-xs);color:var(--st-ink-muted)}
.dev-chip:has(input:checked) .dev-name{color:var(--st-logo)}
/* TTS 变更提示条（橙色预警：改动需重启生效） */
.tts-change{margin-top:14px;border:1px solid rgba(255,152,0,.55);border-radius:var(--st-r-lg);padding:14px 16px;background:rgba(255,152,0,.08);line-height:1.9;font-size:var(--st-fs-md)}
.tts-change .warn{display:flex;align-items:center;gap:10px;margin-top:10px;background:rgba(255,107,0,.16);border:1px solid rgba(255,107,0,.6);color:#e65100;border-radius:8px;padding:9px 14px;font-weight:600}
.hint{color:var(--st-ink-muted);font-size:var(--st-fs-xs);margin-top:8px;line-height:1.6}
code{background:var(--st-surface-2);border:1px solid var(--st-line-soft);padding:1px 6px;border-radius:6px;font:400 .9em var(--st-font-mono)}
audio{border-radius:10px}
</style>
</head>
<body>
<header class="st-header">
  <span class="brand"><span class="logo"><svg viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="灵"><path d="M26.5 13.3 A 11 11 0 1 1 19.2 6" stroke="var(--st-logo)" stroke-width="2.8" stroke-linecap="round" opacity=".3"/><path d="M11 16.5 Q13.4 13.3 15.8 16.5 T20.6 16.5" stroke="var(--st-logo)" stroke-width="2.2" stroke-linecap="round"/><path d="M23.8 3.6 Q23.8 8.7 28.9 8.7 Q23.8 8.7 23.8 13.8 Q23.8 8.7 18.7 8.7 Q23.8 8.7 23.8 3.6 Z" fill="var(--st-logo)" opacity=".45"/></svg></span><span data-i18n="brand.name">灵</span><span class="brand-sub" data-i18n="brand.sub">控制台</span></span>
  <span class="st-header__spacer"></span>
  <span class="st-pill"><span class="st-pill__dot" id="statusDot"></span><span id="statusText" data-i18n="status.connecting">连接中</span></span>
  <span class="st-pill" id="uptime">--</span>
  <span class="st-pill" id="pid">--</span>
  <button class="st-btn--lang" id="langBtn" data-i18n-title="lang.toggle" title="Switch to English">EN</button>
  <button class="st-btn--icon" id="themeBtn" data-i18n-title="theme.toggle" data-i18n-aria="theme.aria" title="浅色 / 深色" aria-label="在浅色和深色主题间切换">
    <svg class="icon-moon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
    <svg class="icon-sun" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="5.64"/></svg>
  </button>
</header>

<div class="st-subbar">
  <div class="st-tabs" role="tablist" aria-label="视图" data-i18n-aria="tabs.aria">
    <button class="st-tab" data-tab="agent" data-i18n="tab.agent">接入 OpenCode</button>
    <button class="st-tab" data-tab="voice" data-i18n="tab.voice" id="tabBtnVoice">音色</button>
    <button class="st-tab" data-tab="settings" data-i18n="tab.settings">设置</button>
    <button class="st-tab active" data-tab="monitor" data-i18n="tab.monitor">监控</button>
    <button class="st-tab" data-tab="system" data-i18n="tab.system">系统</button>
  </div>
  <span class="hwbar" id="hw" data-i18n="hw.loading">正在读取硬件…</span>
</div>

<main>

  <section id="tab-agent" class="hidden">
    <div class="grid">
      <div class="card span-5">
        <h2 data-i18n="agent.title">选择 Agent 与会话</h2>
        <label data-i18n="agent.project">项目（工作目录）</label>
        <select id="projectSelect"></select>
        <div class="hint" data-i18n="agent.projectHint">可切换到其他项目，列出并绑定它们的会话</div>
        <label data-i18n="agent.agentLabel">OpenCode Agent</label>
        <select id="agentSelect"></select>
        <div class="hint" id="agentDesc" data-i18n="agent.agentDesc">选择负责语音对话的 agent</div>
        <label data-i18n="agent.session">会话</label>
        <select id="sessionSelect"></select>
        <div class="hint" id="sessionInfo" data-i18n="agent.sessionHint">选择要接入的 OpenCode 会话</div>
        <div class="row" style="margin-top:12px">
          <button onclick="loadAgentState()" data-i18n="agent.refresh">刷新列表</button>
          <button onclick="applyAgentSelection()" data-i18n="agent.bind">绑定并应用 Agent</button>
        </div>
      </div>
      <div class="card span-7">
        <h2 data-i18n="agent.current">当前接入</h2>
        <div id="agentCurrent"><div class="hint" data-i18n="agent.notRead">尚未读取</div></div>
        <label data-i18n="agent.newTitle">新建语音会话标题（可选）</label>
        <input id="newSessionTitle" data-i18n-placeholder="agent.newTitlePlaceholder" placeholder="留空自动生成，例如：语音会话 12-07 16:30">
        <div class="row" style="margin-top:12px">
          <button onclick="createAgentSession()" data-i18n="agent.create">新建并绑定会话</button>
        </div>
        <div class="hint" style="margin-top:14px" data-i18n="agent.bindHint">「绑定并应用」会：保存会话/Agent 到配置，并把该会话的 agent 切换为所选 Agent。支持绑定其他项目的会话；旧的 auto 模式下一次对话会使用新会话；MCP 主动模式由外部 Agent 自行管理会话。</div>
      </div>
    </div>
  </section>

  <section id="tab-voice" class="hidden">
    <div class="grid">
      <div class="card span-7">
        <h2 data-i18n="voice.title">我的音色</h2>
        <div id="voiceList"></div>
        <div class="hint" data-i18n="voice.hint">点击“试听”会走当前 TTS 服务，不会在助手进程里重复加载模型。</div>
      </div>
      <div class="card span-5">
        <h2 data-i18n="voice.add">添加克隆音色</h2>
        <label data-i18n="voice.refAudio">参考音频（建议 5–20 秒清晰人声）</label>
        <input type="file" id="voiceFile" accept="audio/*">
        <label data-i18n="voice.name">音色名称</label>
        <input id="voiceName" data-i18n-placeholder="voice.namePlaceholder" placeholder="例如：我的声音">
        <label data-i18n="voice.refText">参考音频文字（可选，提升克隆效果）</label>
        <textarea id="voiceText" style="min-height:64px" data-i18n-placeholder="voice.refTextPlaceholder" placeholder="这段参考音频里说的话，例如：如果把人生比作游戏……"></textarea>
        <div class="row" style="margin-top:12px">
          <button onclick="uploadVoice()" data-i18n="voice.upload">上传并保存</button>
          <button class="ghost" onclick="previewVoice('')" data-i18n="voice.previewDefault">试听默认</button>
        </div>
        <audio id="preview" controls style="width:100%;margin-top:14px"></audio>
      </div>
    </div>
  </section>

  <section id="tab-settings" class="hidden">
    <div class="grid">
      <div class="card span-6">
        <h2 data-i18n="settings.chat">对话与提示词</h2>
        <label data-i18n="settings.sysPrompt">系统提示词</label>
        <textarea id="llm_prompt"></textarea>
        <label data-i18n="settings.voicePrefix">消息前缀（每条语音消息开头固定携带，如【语音消息】；清空=不带）</label>
        <input id="llm_voice_prefix">
        <div class="row">
          <div style="flex:1"><label data-i18n="settings.llmTimeout">LLM 超时（秒）</label><input id="llm_timeout" type="number" step="1"></div>
          <div style="flex:1"><label data-i18n="settings.activeWindow">活跃窗口（秒）</label><input id="wake_active" type="number" step="1"></div>
        </div>
        <label data-i18n="settings.wakeWords">唤醒词（逗号分隔；汉字或空格分写的拼音带声调，如 jia1 wei2 si1）</label>
        <input id="wake_words">
        <label data-i18n="settings.bargeWords">打断词（逗号分隔；汉字或拼音）</label>
        <input id="wake_barge">
        <div class="hint" data-i18n="settings.bargeHint">打断音量门槛在<b>监控页</b>调整：麦克风音量图上的橙色线，拖动即生效。</div>
      </div>
      <div class="card span-6">
        <h2 data-i18n="settings.audio">音频与识别</h2>
        <div class="row">
          <div style="flex:1"><label data-i18n="settings.asrBackend">ASR 后端</label><select id="asr_backend"><option value="sensevoice">SenseVoice</option><option value="whisper">Whisper</option></select></div>
          <div style="flex:1"><label data-i18n="settings.asrDevice">ASR 设备</label><select id="asr_device"><option value="cpu">CPU</option><option value="cuda">CUDA</option><option value="cuda:0">CUDA:0</option><option value="cuda:1">CUDA:1</option></select></div>
        </div>
        <label data-i18n="settings.silence">静音切句（秒）</label><input id="audio_silence" type="number" step="0.1">
        <label data-i18n="settings.ttsBackend">TTS 后端</label><select id="tts_backend" onchange="onTtsBackendChange()"></select>
        <label data-i18n="settings.ttsDevice">TTS 设备（多选；勾选参与合成的卡）</label>
        <div id="tts_devices" class="dev-chips"></div>
        <div id="ttsChangeNote" class="hidden"></div>
      </div>
      <div class="card span-12">
        <label style="display:flex;gap:10px;align-items:center;margin-bottom:12px;cursor:pointer">
          <input type="checkbox" id="autostart" style="width:auto;height:auto;margin:0" onchange="setAutostart(this.checked)">
          <span data-i18n="settings.autostart">开机自启（登录桌面后自动启动语音助手；需要 systemd 部署）</span>
        </label>
        <div class="row">
          <button onclick="saveConfig()" data-i18n="settings.save">保存配置</button>
          <button class="ghost" onclick="resetDefaults()" data-i18n="settings.reset">恢复默认</button>
          <button class="ghost" onclick="restartService()" data-i18n="settings.restart">一键重启服务</button>
          <span class="hint" data-i18n-html="settings.saveHintHtml">保存到 <code id="configPath">~/.config/vas/config.json</code>；后端/唤醒词等需要重启生效。「恢复默认」只填表单，需再点保存。</span>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-monitor" class="hidden">
    <div class="grid">
      <div class="card span-6">
        <h2 data-i18n="monitor.system">系统实时</h2>
        <div class="metrics" id="monTiles"></div>
        <div class="hint" data-i18n-html="monitor.sysHint">约 2 秒自动刷新；迷你曲线为近期趋势。</div>
      </div>
      <div class="card span-6">
        <h2 data-i18n="monitor.mic">麦克风音量</h2>
        <div class="metric" id="monMic">--<small data-i18n="monitor.currentLevel">当前音量</small></div>
        <canvas id="cvMic" height="170" style="width:100%;margin-top:6px"></canvas>
        <div class="hint" data-i18n-html="monitor.micHint">最近 30 秒输入音量。<b style="color:#22c55e">绿线=讲话门限</b>（唤醒后低于它不算说话）、<b style="color:#f97316">橙线=打断门限</b>（朗读时低音量帧不判打断，抗视频外放）——两条线都可以直接拖，松手生效并保存。唤醒由关键词模型概率判定，无音量线。线拖低=更灵敏，拖高=更抗噪。</div>
      </div>
      <div class="card span-12">
        <h2 data-i18n="monitor.turns">对话明细（最近 60 轮）</h2>
        <div class="scroll">
          <table><thead><tr><th data-i18n="monitor.th.time">时间</th><th data-i18n="monitor.th.you">你说</th><th data-i18n="monitor.th.asr">ASR</th><th data-i18n="monitor.th.llm">LLM 首字</th><th data-i18n="monitor.th.total">总耗时</th><th data-i18n="monitor.th.status">状态</th></tr></thead>
          <tbody id="monTurns"></tbody></table>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-system" class="hidden">
    <div class="grid">
      <div class="card span-5">
        <h2 data-i18n="system.preload">模型预加载</h2>
        <table><thead><tr><th data-i18n="system.th.module">模块</th><th data-i18n="system.th.status">状态</th><th data-i18n="system.th.ms">耗时</th></tr></thead><tbody id="models"></tbody></table>
      </div>
      <div class="card span-7">
        <h2 data-i18n="system.services">服务与硬件</h2>
        <div id="services"></div>
        <div id="hardware" style="margin-top:10px"></div>
      </div>
      <div class="card span-12">
        <h2 data-i18n="system.events">系统事件</h2>
        <div class="scroll" id="events"></div>
      </div>
      <div class="card span-12">
        <div class="row" style="justify-content:space-between">
          <h2 style="margin:0" data-i18n="system.logs">日志尾部</h2>
          <button class="ghost" onclick="loadLogs()" data-i18n="system.refresh">刷新</button>
        </div>
        <pre id="logs" data-i18n="system.logsPlaceholder">点击刷新读取日志</pre>
      </div>
    </div>
  </section>

</main>

<div class="toast" id="toast"></div>
<script>
let STATE = null, CONFIG = null;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
// ── 中英双语 i18n ──
let LANG='zh';
const I18N={
zh:{
 'tabs.aria':'视图','tab.agent':'接入 OpenCode','tab.voice':'音色','tab.settings':'设置','tab.monitor':'监控','tab.system':'系统',
 'brand.name':'灵','brand.sub':'控制台',
 'status.connecting':'连接中','status.running':'运行中','status.failed':'连接失败','status.uptime':'运行',
 'hw.cores':'核','hw.cpuGpu':'CPU {cores} 核 · GPU {gpus} 空闲','hw.cpuRam':'CPU {cores} 核 · 内存 {ram}G · 无独显','hw.free':'空闲',
 'theme.toggle':'浅色 / 深色','theme.aria':'在浅色和深色主题间切换','lang.toggle':'切换到英文',
 'hw.loading':'正在读取硬件…',
 'agent.title':'选择 Agent 与会话','agent.project':'项目（工作目录）','agent.projectHint':'可切换到其他项目，列出并绑定它们的会话','agent.agentLabel':'OpenCode Agent','agent.agentDesc':'选择负责语音对话的 agent','agent.session':'会话','agent.sessionHint':'选择要接入的 OpenCode 会话','agent.refresh':'刷新列表','agent.bind':'绑定并应用 Agent','agent.current':'当前接入','agent.newTitle':'新建语音会话标题（可选）','agent.newTitlePlaceholder':'留空自动生成，例如：语音会话 12-07 16:30','agent.create':'新建并绑定会话','agent.bindHint':'「绑定并应用」会：保存会话/Agent 到配置，并把该会话的 agent 切换为所选 Agent。支持绑定其他项目的会话；旧的 auto 模式下一次对话会使用新会话；MCP 主动模式由外部 Agent 自行管理会话。','agent.notRead':'尚未读取','agent.unbound':'未绑定','agent.lblTitle':'标题','agent.lblModel':'模型','agent.lblLastActive':'最后活动','agent.lblDir':'目录','agent.currentConfig':'（当前配置）','agent.noSessions':'（没有可选会话）','agent.readFailed':'读取失败：',
 'voice.title':'我的音色','voice.hint':'点击"试听"会走当前 TTS 服务，不会在助手进程里重复加载模型。','voice.add':'添加克隆音色','voice.refAudio':'参考音频（建议 5–20 秒清晰人声）','voice.name':'音色名称','voice.namePlaceholder':'例如：我的声音','voice.refText':'参考音频文字（可选，提升克隆效果）','voice.refTextPlaceholder':'这段参考音频里说的话，例如：如果把人生比作游戏……','voice.upload':'上传并保存','voice.previewDefault':'试听默认','voice.builtin':'内置','voice.default':'默认','voice.preview':'试听','voice.setDefault':'设为默认','voice.delete':'删除','voice.empty':'还没有自定义音色，上传一段参考音频即可克隆。',
 'settings.chat':'对话与提示词','settings.sysPrompt':'系统提示词','settings.voicePrefix':'消息前缀（每条语音消息开头固定携带，如【语音消息】；清空=不带）','settings.llmTimeout':'LLM 超时（秒）','settings.activeWindow':'活跃窗口（秒）','settings.wakeWords':'唤醒词（逗号分隔；汉字或空格分写的拼音带声调，如 jia1 wei2 si1）','settings.bargeWords':'打断词（逗号分隔；汉字或拼音）','settings.bargeHint':'打断音量门槛在监控页调整：麦克风音量图上的橙色线，拖动即生效。','settings.audio':'音频与识别','settings.asrBackend':'ASR 后端','settings.asrDevice':'ASR 设备','settings.silence':'静音切句（秒）','settings.ttsBackend':'TTS 后端','ttsOpt.qwen3':'Qwen3','ttsOpt.qwen3Ready':'Qwen3（已就绪 · 显存约 2G/卡）','ttsOpt.qwen3Need':'Qwen3（需下载 2.4G · 显存约 2G/卡）','ttsOpt.cosy':'CosyVoice','ttsOpt.cosyReady':'CosyVoice（已就绪 · 显存约 2.7G）','ttsOpt.cosyNeed':'CosyVoice（需下载 5.4G · 显存约 2.7G）','ttsOpt.edge':'EdgeTTS（免下载 · 显存 0 · 需联网）','settings.ttsDevice':'TTS 设备（多选；勾选参与合成的卡）','settings.save':'保存配置','settings.reset':'恢复默认','settings.autostart':'开机自启（登录桌面后自动启动语音助手；需要 systemd 部署）','settings.restart':'一键重启服务','settings.saveHint':'保存到 ~/.config/vas/config.json；后端/唤醒词等需要重启生效。「恢复默认」只填表单，需再点保存。','settings.saveHintHtml':'保存到 <code id="configPath">~/.config/vas/config.json</code>；后端/唤醒词等需要重启生效。「恢复默认」只填表单，需再点保存。',
 'monitor.system':'系统实时','monitor.sysHint':'约 2 秒自动刷新；迷你曲线为近期趋势。','monitor.mic':'麦克风音量','monitor.currentLevel':'当前音量','monitor.micHint':'最近 30 秒输入音量。<b style="color:#22c55e">绿线=讲话门限</b>（唤醒后低于它不算说话）、<b style="color:#f97316">橙线=打断门限</b>（朗读时低音量帧不判打断，抗视频外放）——两条线都可以直接拖，松手生效并保存。唤醒由关键词模型概率判定，无音量线。线拖低=更灵敏，拖高=更抗噪。','monitor.turns':'对话明细（最近 60 轮）','monitor.th.time':'时间','monitor.th.you':'你说','monitor.th.asr':'ASR','monitor.th.llm':'LLM 首字','monitor.th.total':'总耗时','monitor.th.status':'状态','monitor.normal':'正常','monitor.interrupted':'已打断','monitor.error':'错误','monitor.noRecords':'暂无记录','monitor.levelPct':'当前音量（%）','mon.mem':'内存','mon.util':'利用率','mon.vram':'显存','mon.tempPower':'温度/功耗','mon.wLimit':'上限',
 'system.preload':'模型预加载','system.th.module':'模块','system.th.status':'状态','system.th.ms':'耗时','system.services':'服务与硬件','system.events':'系统事件','system.logs':'日志尾部','system.refresh':'刷新','system.logsPlaceholder':'点击刷新读取日志','system.loaded':'已加载','system.failed':'失败','system.online':'在线','system.notReady':'未就绪','system.error':'错误','system.noEvents':'暂无事件','system.noServices':'暂无服务信息','system.autotune':'自动调参','system.ttsOrder':'TTS 顺序','system.configFile':'配置文件','system.preloadEmpty':'启动时预加载关闭或尚未完成',
 'toast.selectFile':'请选择音频文件','toast.fillName':'请填写音色名称','toast.voiceSaved':'音色已保存','toast.defaultSet':'已设为默认音色，建议重启助手让主链路生效','toast.confirmDelete':'确定删除音色 {name}？','toast.saved':'已保存','toast.savedRestart':'已保存，重启后完全生效','toast.defaultsFilled':'已填入默认值，记得点「保存配置」','toast.confirmReset':'把表单填回默认配置？只是填充，点「保存配置」才会生效。','toast.selectSession':'请选择会话','toast.selectAgent':'请选择 Agent','toast.autostartOn':'已开启开机自启','toast.autostartOff':'已关闭开机自启','toast.confirmRestart':'重启语音助手？麦克风监听会中断约半分钟。','toast.restarting':'服务重启中，恢复后页面自动刷新','toast.restartTimeout':'服务还没恢复，请稍后手动刷新','toast.ttsDevMin':'至少保留一个 TTS 设备','ttsChange.backend':'TTS 后端','ttsChange.devices':'TTS 设备','ttsChange.modelNeed':'需要下载模型','ttsChange.modelReady':'模型已就绪','ttsChange.download':'下载模型','ttsChange.downloading':'模型下载中','ttsChange.dlDone':'模型下载完成，重启后生效','ttsChange.dlErr':'模型下载失败','ttsChange.warn':'需要重启服务才会生效，重启期间麦克风中断约半分钟','ttsChange.restart':'立即重启','toast.applyFailed':'应用失败','toast.boundApplied':'已绑定并切换 Agent','toast.boundSaved':'已保存会话/Agent','toast.created':'已新建并绑定会话','toast.createFailed':'新建失败','toast.sessionInfo':'选择要接入的 OpenCode 会话','gate.speech':'讲话门限','gate.barge':'打断门限','gate.applied':'已生效'
},
en:{
 'tabs.aria':'View','tab.agent':'OpenCode','tab.voice':'Voices','tab.settings':'Settings','tab.monitor':'Monitor','tab.system':'System',
 'brand.name':'Ling','brand.sub':'Console',
 'status.connecting':'Connecting…','status.running':'Running','status.failed':'Connection failed','status.uptime':'Uptime',
 'hw.cores':'cores','hw.cpuGpu':'CPU {cores} cores · GPU {gpus} free','hw.cpuRam':'CPU {cores} cores · RAM {ram}G · no discrete GPU','hw.free':'free',
 'theme.toggle':'Light / Dark','theme.aria':'Toggle light/dark theme','lang.toggle':'切换到中文',
 'hw.loading':'Reading hardware…',
 'agent.title':'Select Agent & Session','agent.project':'Project (working directory)','agent.projectHint':'Switch projects and bind their sessions','agent.agentLabel':'OpenCode Agent','agent.agentDesc':'Select the agent for voice chat','agent.session':'Session','agent.sessionHint':'Select the OpenCode session to bind','agent.refresh':'Refresh','agent.bind':'Bind & Apply','agent.current':'Current Binding','agent.newTitle':'New session title (optional)','agent.newTitlePlaceholder':'Leave blank to auto-generate','agent.create':'Create & Bind','agent.bindHint':'"Bind & Apply" saves the session/agent to config and switches the session agent. Sessions from other projects can be bound; in legacy auto mode the next turn uses the new session; MCP mode is managed by the external agent.','agent.notRead':'Not loaded yet','agent.unbound':'Unbound','agent.lblTitle':'Title','agent.lblModel':'Model','agent.lblLastActive':'Last active','agent.lblDir':'Directory','agent.currentConfig':' (current config)','agent.noSessions':'(no sessions available)','agent.readFailed':'Read failed: ',
 'voice.title':'My Voices','voice.hint':'Preview uses the current TTS service; the model is not loaded again in the assistant process.','voice.add':'Add Cloned Voice','voice.refAudio':'Reference audio (5-20s clear voice)','voice.name':'Voice name','voice.namePlaceholder':'e.g. My Voice','voice.refText':'Reference text (optional, improves cloning)','voice.refTextPlaceholder':'What the reference audio says, e.g. If life were a game…','voice.upload':'Upload & Save','voice.previewDefault':'Preview Default','voice.builtin':'Built-in','voice.default':'Default','voice.preview':'Preview','voice.setDefault':'Set Default','voice.delete':'Delete','voice.empty':'No custom voices yet. Upload a reference audio to clone one.',
 'settings.chat':'Conversation & Prompt','settings.sysPrompt':'System prompt','settings.voicePrefix':'Message prefix (prepended to each voice message; clear to disable)','settings.llmTimeout':'LLM timeout (s)','settings.activeWindow':'Active window (s)','settings.wakeWords':'Wake words (comma-separated; hanzi or toned pinyin, e.g. jia1 wei2 si1)','settings.bargeWords':'Barge-in words (comma-separated; hanzi or pinyin)','settings.bargeHint':'Adjust the barge-in volume threshold on the Monitor page: drag the orange line on the mic chart.','settings.audio':'Audio & Recognition','settings.asrBackend':'ASR backend','settings.asrDevice':'ASR device','settings.silence':'Silence segmentation (s)','settings.ttsBackend':'TTS backend','ttsOpt.qwen3':'Qwen3','ttsOpt.qwen3Ready':'Qwen3 (ready · ~2G VRAM/card)','ttsOpt.qwen3Need':'Qwen3 (download 2.4G · ~2G VRAM/card)','ttsOpt.cosy':'CosyVoice','ttsOpt.cosyReady':'CosyVoice (ready · ~2.7G VRAM)','ttsOpt.cosyNeed':'CosyVoice (download 5.4G · ~2.7G VRAM)','ttsOpt.edge':'EdgeTTS (no download · no VRAM · needs internet)','settings.ttsDevice':'TTS devices (multi-select; checked GPUs run synthesis)','settings.save':'Save Config','settings.reset':'Reset Defaults','settings.autostart':'Start at login (auto-start the voice assistant when you log in; requires systemd deployment)','settings.restart':'Restart Service','settings.saveHint':'Saved to ~/.config/vas/config.json; backend/wake words need a restart. "Reset Defaults" only fills the form — click Save to apply.','settings.saveHintHtml':'Saved to <code id="configPath">~/.config/vas/config.json</code>; backend/wake words need a restart. "Reset Defaults" only fills the form — click Save to apply.',
 'monitor.system':'System Live','monitor.sysHint':'Auto-refreshes about every 2s; sparklines show recent trends.','monitor.mic':'Microphone Level','monitor.currentLevel':'Current level','monitor.micHint':'Last 30s input level. <b style="color:#22c55e">Green=speech threshold</b>, <b style="color:#f97316">Orange=barge-in threshold</b>. Drag either line; releases save. Wake is decided by the KWS model, no level line. Lower=more sensitive, higher=more noise-proof.','monitor.turns':'Recent Turns (last 60)','monitor.th.time':'Time','monitor.th.you':'You','monitor.th.asr':'ASR','monitor.th.llm':'LLM 1st','monitor.th.total':'Total','monitor.th.status':'Status','monitor.normal':'OK','monitor.interrupted':'Interrupted','monitor.error':'Error','monitor.noRecords':'No records yet','monitor.levelPct':'Current level (%)','mon.mem':'Memory','mon.util':'util','mon.vram':'VRAM','mon.tempPower':'Temp/Power','mon.wLimit':'limit',
 'system.preload':'Model Preload','system.th.module':'Module','system.th.status':'Status','system.th.ms':'Time','system.services':'Services & Hardware','system.events':'System Events','system.logs':'Log Tail','system.refresh':'Refresh','system.logsPlaceholder':'Click Refresh to load logs','system.loaded':'Loaded','system.failed':'Failed','system.online':'Online','system.notReady':'Not ready','system.error':'Error','system.noEvents':'No events','system.noServices':'No service info','system.autotune':'Auto-tune','system.ttsOrder':'TTS order','system.configFile':'Config file','system.preloadEmpty':'Preload disabled or not finished',
 'toast.selectFile':'Please select an audio file','toast.fillName':'Please enter a voice name','toast.voiceSaved':'Voice saved','toast.defaultSet':'Set as default; restart the assistant for the main path','toast.confirmDelete':'Delete voice {name}?','toast.saved':'Saved','toast.savedRestart':'Saved; fully effective after restart','toast.defaultsFilled':'Defaults filled; remember to click Save','toast.confirmReset':'Reset the form to defaults? This only fills the form — click Save to apply.','toast.selectSession':'Please select a session','toast.selectAgent':'Please select an agent','toast.autostartOn':'Start at login enabled','toast.autostartOff':'Start at login disabled','toast.confirmRestart':'Restart the voice assistant? Mic listening will be down for about 30 seconds.','toast.restarting':'Restarting; page refreshes automatically when back','toast.restartTimeout':'Service not back yet; refresh manually later','toast.ttsDevMin':'Keep at least one TTS device','ttsChange.backend':'TTS backend','ttsChange.devices':'TTS devices','ttsChange.modelNeed':'Model download needed','ttsChange.modelReady':'Model already downloaded','ttsChange.download':'Download Model','ttsChange.downloading':'Downloading model','ttsChange.dlDone':'Model downloaded — restart to apply','ttsChange.dlErr':'Model download failed','ttsChange.warn':'Restart required to apply — mic down for about 30 seconds','ttsChange.restart':'Restart Now','toast.applyFailed':'Apply failed','toast.boundApplied':'Bound and switched agent','toast.boundSaved':'Session/agent saved','toast.created':'Session created and bound','toast.createFailed':'Create failed','toast.sessionInfo':'Select the OpenCode session to bind','gate.speech':'Speech threshold','gate.barge':'Barge threshold','gate.applied':'applied'
}
};
function t(key,vars){const c=I18N[LANG]||{};let s=c[key];if(s==null)s=I18N.zh[key];if(s==null)return key;if(vars)s=String(s).replace(/\{(\w+)\}/g,(m,k)=>vars[k]!=null?String(vars[k]):m);return s}
function applyI18n(){
 document.querySelectorAll('[data-i18n]').forEach(el=>{const v=(I18N[LANG]||{})[el.dataset.i18n];if(v!=null)el.textContent=v});
 document.querySelectorAll('[data-i18n-html]').forEach(el=>{const v=(I18N[LANG]||{})[el.dataset.i18nHtml];if(v!=null)el.innerHTML=v});
 document.querySelectorAll('[data-i18n-title]').forEach(el=>{const v=(I18N[LANG]||{})[el.dataset.i18nTitle];if(v!=null)el.title=v});
 document.querySelectorAll('[data-i18n-aria]').forEach(el=>{const v=(I18N[LANG]||{})[el.dataset.i18nAria];if(v!=null)el.setAttribute('aria-label',v)});
 document.querySelectorAll('[data-i18n-placeholder]').forEach(el=>{const v=(I18N[LANG]||{})[el.dataset.i18nPlaceholder];if(v!=null)el.placeholder=v});
 const lb=$('langBtn');if(lb)lb.textContent=LANG==='zh'?'EN':'中';
 document.documentElement.lang=LANG==='zh'?'zh-CN':'en';
}
function toggleLang(){LANG=LANG==='zh'?'en':'zh';try{localStorage.setItem('vas.lang',LANG)}catch(_){};applyI18n();rerender()}
function rerender(){
 if(STATE)renderState(STATE);
 if(AGENT_STATE)renderAgentState(AGENT_STATE);
 if(!$('tab-monitor').classList.contains('hidden'))loadMonitor();
 loadVoices();
 renderTtsBackendOptions();   // 语言切换后重刷后端选项文案
 renderTtsDevices();          // 设备芯片文案同步
}
(function(){let s=null;try{s=localStorage.getItem('vas.lang')}catch(_){};LANG=s==='en'?'en':'zh'})();
function toast(msg){const t=$('toast');t.textContent=msg;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2200)}
// 时长自动进位：秒 → 分 → 时 → 天
function fmtDur(sec){
  sec=Math.max(0,Math.round(sec||0));
  if(sec<60)return sec+'s';
  if(sec<3600){const m=Math.floor(sec/60),s=sec%60;return s?m+'m '+s+'s':m+'m'}
  if(sec<86400){const h=Math.floor(sec/3600),m=Math.floor(sec%3600/60);return m?h+'h '+m+'m':h+'h'}
  const d=Math.floor(sec/86400),h=Math.floor(sec%86400/3600);
  return h?d+'d '+h+'h':d+'d';
}
async function api(path, opts){const r=await fetch(path,opts);if(!r.ok){let e='HTTP '+r.status;try{e=(await r.json()).error||e}catch(_){ }throw new Error(e)}return r.json()}
function switchTab(name){
  document.querySelectorAll('.st-tab').forEach(b=>b.classList.toggle('active',b.dataset.tab===name));
  ['agent','voice','settings','monitor','system'].forEach(n=>$('tab-'+n).classList.toggle('hidden',n!==name));
  if(name==='system') loadLogs();
  if(name==='agent') loadAgentState();
  if(name==='monitor'){loadMonitor();monTimer=setInterval(()=>{if(!document.hidden)loadMonitor()},2000)}
  else{clearInterval(monTimer);monTimer=null}
}
let monTimer=null;
document.querySelectorAll('.st-tab').forEach(b=>b.onclick=()=>switchTab(b.dataset.tab));
// 主题切换：与 Strata 页面一致，选择存 localStorage，切换后监控图表立即重绘
function toggleTheme(){
  const cur=document.documentElement.dataset.theme==='dark'?'light':'dark';
  document.documentElement.dataset.theme=cur;
  try{localStorage.setItem('vas.theme',cur)}catch(_){}
  if(!$('tab-monitor').classList.contains('hidden'))loadMonitor();
}
$('themeBtn').onclick=toggleTheme;
$('langBtn').onclick=toggleLang;
applyI18n();

function ms(v){return v?Math.round(v)+'ms':'--'}
function renderState(s){
  STATE=s; const st=s.state||{}, m=st.metrics||{}, hw=s.hardware||{};
  updateVoiceTab();
  renderTtsDevices();   // GPU 数量未知时先只画 CPU；硬件到位后自动补画显卡
  $('statusDot').className='st-pill__dot dot--ok'; $('statusText').textContent=t('status.running');
  $('uptime').textContent=t('status.uptime')+' '+fmtDur(st.uptime_sec||0);
  $('pid').textContent='PID '+(s.pid||'--');
  $('hw').textContent=hw.gpus&&hw.gpus.length
    ? t('hw.cpuGpu',{cores:hw.cpu_cores||'?',gpus:hw.gpus.map(g=>g.name+' '+g.free_mb+'MB '+t('hw.free')).join(' / ')})
    : t('hw.cpuRam',{cores:hw.cpu_cores||'?',ram:Math.round((hw.ram_total_mb||0)/1024)});
  const ev=$('events'); ev.innerHTML=(st.events||[]).length?(st.events||[]).slice().reverse().map(e=>`<div class="kv"><span>${esc(e.ts_iso||'')}</span><span>[${esc(e.level||'info')}] ${esc(e.text||'')}</span></div>`).join(''):`<div class="hint">${esc(t('system.noEvents'))}</div>`;
  const models=$('models'); const pre=(s.preload||[]).slice();
  models.innerHTML=pre.length?pre.map(p=>`<tr><td>${esc(p.name)}</td><td><span class="badge ${p.ok?'ok':'err'}">${p.ok?esc(t('system.loaded')):esc(t('system.failed'))}</span></td><td>${Math.round(p.ms||0)}ms</td></tr>`).join(''):`<tr><td colspan="3" class="hint">${esc(t('system.preloadEmpty'))}</td></tr>`;
  const svc=$('services'); const services=s.services||{};
  const svcOk=v=>{
    if(!v)return false;
    if(v.online===true||v.loaded===true||v.available===true)return true;
    if(Array.isArray(v.backends))return v.backends.some(svcOk);
    if(v.backends&&typeof v.backends==='object')return Object.values(v.backends).some(svcOk);
    return v.error===undefined&&v.backend==='webui';
  };
  const svcNames=v=>{
    if(!v)return '';
    if(Array.isArray(v.backends))return v.backends.map(b=>b.backend||b.name||'').filter(Boolean).join(' / ');
    if(v.backends&&typeof v.backends==='object')return Object.keys(v.backends).join(' / ');
    return v.backend||v.name||'';
  };
  svc.innerHTML=Object.entries(services).map(([k,v])=>{
    const ok=svcOk(v); const names=svcNames(v);
    let text=v&&v.error?(t('system.error')+': '+v.error):(ok?t('system.online'):t('system.notReady'));
    if(ok&&names)text+=' · '+names;
    return `<div class="kv"><span>${esc(k)}</span><span><span class="badge ${ok?'ok':'warn'}">${esc(text)}</span></span></div>`;
  }).join('')||`<div class="hint">${esc(t('system.noServices'))}</div>`;
  $('hardware').innerHTML=`<div class="kv"><span>${esc(t('system.autotune'))}</span><span>${esc((s.tuning&&s.tuning.reason)||'--')}</span></div>
    <div class="kv"><span>${esc(t('system.ttsOrder'))}</span><span>${esc((s.tts_order||[]).join(' → ')||'--')}</span></div>
    <div class="kv"><span>${esc(t('system.configFile'))}</span><span>${esc(s.config_file||'--')}</span></div>`;
}
async function loadState(){try{renderState(await api('/api/state'))}catch(e){$('statusDot').className='st-pill__dot dot--err';$('statusText').textContent=t('status.failed');console.error(e)}}

// ── 监控页：canvas 折线图 + 实时轮询 ──
const SYS_HIST={cpu:[],mem:[]}, GPU_HIST={}, SYS_MAX=150;
// Strata 风格迷你曲线（SVG sparkline）
function sparkSVG(vals,tone){
  const v=(vals||[]).filter(x=>x!=null);
  if(v.length<2)return '<svg class="st-metric__spark" viewBox="0 0 100 32" preserveAspectRatio="none"></svg>';
  const top=Math.max(1,...v);
  const pts=v.map((x,i)=>[(i/(v.length-1))*100,30-(x/top)*26]);
  const line=pts.map((p,i)=>`${i?'L':'M'}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join('');
  return `<svg class="st-metric__spark"${tone?` data-tone="${tone}"`:''} viewBox="0 0 100 32" preserveAspectRatio="none"><path fill="currentColor" opacity=".12" d="${line}L100,32L0,32Z"/><path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke" d="${line}"/></svg>`;
}
function metricCard(label,val,unit,sub,spark,tone){
  return `<div class="st-metric"><span class="st-metric__label">${esc(label)}</span><span class="st-metric__value">${val}${unit?`<small>${esc(unit)}</small>`:''}</span><span class="st-metric__sub">${esc(sub||'')}</span>${spark||''}</div>`;
}
function chart(cv,series,opts){
  opts=opts||{};
  const dpr=window.devicePixelRatio||1;
  // 基准高度缓存进 dataset：cv.height 赋值会同步回写 height 属性，
  // 直接读属性会在高 DPI（dpr>1）下每次重绘翻倍，页面越刷越高
  const w=cv.clientWidth||560,h=parseInt(cv.dataset.baseH||cv.getAttribute('height'))||150;
  cv.dataset.baseH=h;
  cv.width=Math.round(w*dpr);cv.height=Math.round(h*dpr);cv.style.height=h+'px';
  const ctx=cv.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const pad={l:46,r:10,t:12,b:18},iw=w-pad.l-pad.r,ih=h-pad.t-pad.b;
  let xMin=opts.xMin,xMax=opts.xMax,yMax=opts.yMax||0;
  if(xMin==null){xMin=Infinity;xMax=-Infinity}
  series.forEach(s=>s.points.forEach(p=>{
    if(p[1]>yMax)yMax=p[1];
    if(p[0]<xMin)xMin=p[0];if(p[0]>xMax)xMax=p[0];
  }));
  if(!isFinite(xMin)){xMin=0;xMax=1}
  yMax=yMax>0?(opts.noPad?yMax:yMax*1.12):1;   // noPad=刻度严格到顶（如固定 0-100%）
  const X=x=>pad.l+iw*(x-xMin)/((xMax-xMin)||1),Y=y=>pad.t+ih*(1-y/yMax);
  const cs=getComputedStyle(document.documentElement);
  ctx.strokeStyle=cs.getPropertyValue('--st-chart-grid').trim()||'rgba(0,0,0,.08)';
  ctx.fillStyle=cs.getPropertyValue('--st-ink-muted').trim()||'#6f6f6f';
  ctx.font='11px sans-serif';ctx.textAlign='right';
  for(let i=0;i<=4;i++){const y=pad.t+ih*i/4;
    ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();
    ctx.fillText(opts.fmt?opts.fmt(yMax*(1-i/4)):Math.round(yMax*(1-i/4)),pad.l-6,y+4)}
  const hls=opts.hlines||(opts.hline!=null?[{v:opts.hline,color:'#f59e0b'}]:[]);
  hls.forEach(h=>{if(h.v==null||h.v>yMax)return;ctx.save();ctx.setLineDash([5,4]);
    ctx.strokeStyle=h.color;ctx.beginPath();
    ctx.moveTo(pad.l,Y(h.v));ctx.lineTo(w-pad.r,Y(h.v));ctx.stroke();ctx.restore()});
  series.forEach(s=>{if(!s.points.length)return;
    ctx.strokeStyle=s.color;ctx.lineWidth=1.6;ctx.beginPath();
    s.points.forEach((p,i)=>{i?ctx.lineTo(X(p[0]),Y(p[1])):ctx.moveTo(X(p[0]),Y(p[1]))});
    ctx.stroke()});
  return {X,Y,pad,iw,ih,w,h,xMin,xMax,yMax};   // 几何信息（供交互命中测试）
}
async function loadMonitor(){
  let d;try{d=await api('/api/monitor')}catch(e){return}
  const sys=d.system||{},mem=sys.mem||{},gpus=sys.gpus||[];
  const push=(arr,v)=>{arr.push(v);if(arr.length>SYS_MAX)arr.shift()};
  push(SYS_HIST.cpu,sys.cpu_pct||0);
  push(SYS_HIST.mem,mem.pct||0);
  gpus.forEach(g=>{
    if(!GPU_HIST[g.index])GPU_HIST[g.index]={util:[],temp:[]};
    push(GPU_HIST[g.index].util,g.util_pct!=null?g.util_pct:null);
    push(GPU_HIST[g.index].temp,g.temp_c!=null?g.temp_c:null);
  });
  const cards=[
    metricCard('CPU',sys.cpu_pct!=null?sys.cpu_pct:'--','%','',sparkSVG(SYS_HIST.cpu)),
    metricCard(t('mon.mem'),mem.pct!=null?mem.pct:'--','%',mem.total_mb?Math.round(mem.used_mb/1024)+'/'+Math.round(mem.total_mb/1024)+'G':'',sparkSVG(SYS_HIST.mem)),
  ];
  gpus.forEach(g=>{
    const h=GPU_HIST[g.index]||{util:[],temp:[]};
    cards.push(metricCard('GPU'+g.index+' '+t('mon.util'),Math.round(g.util_pct),'%',
      Math.round(g.used_mb)+'/'+Math.round(g.total_mb)+'MB '+t('mon.vram'),sparkSVG(h.util)));
    if(g.temp_c!=null)cards.push(metricCard('GPU'+g.index+' '+t('mon.tempPower'),Math.round(g.temp_c),'°C',
      Math.round(g.power_w||0)+'W'+(g.power_limit_w?' · '+Math.round(g.power_limit_w)+'W '+t('mon.wLimit'):''),sparkSVG(h.temp,'warn')));
  });
  $('monTiles').innerHTML=cards.join('');
  $('monMic').innerHTML=((d.mic_rms||0)*100).toFixed(1)+'<small>'+esc(t('monitor.levelPct'))+'</small>';
  MIC_DATA=d;
  drawMicChart();
  const turns=d.turns||[];
  $('monTurns').innerHTML=turns.length?turns.slice().reverse().map(row=>{
    const tm=row.timings||{};
    const st=row.error?`<span class="badge err">${esc(t('monitor.error'))}</span>`:(row.interrupted?`<span class="badge warn">${esc(t('monitor.interrupted'))}</span>`:`<span class="badge ok">${esc(t('monitor.normal'))}</span>`);
    return `<tr><td>${esc(row.ts_iso||'')}</td><td>${esc((row.user||'').slice(0,40))}</td><td>${tm.asr_ms?Math.round(tm.asr_ms)+'ms':'--'}</td><td>${tm.llm_first_ms?Math.round(tm.llm_first_ms)+'ms':'--'}</td><td>${tm.total_ms?Math.round(tm.total_ms)+'ms':'--'}</td><td>${st}</td></tr>`;
  }).join(''):`<tr><td colspan="6" class="hint">${esc(t('monitor.noRecords'))}</td></tr>`;
}

function renderVoices(data){
  const list=$('voiceList'); const custom=data.custom||{}; const def=data.default||'';
  let html='';
  (data.spks||[]).forEach(n=>{html+=`<div class="voice"><span class="name">${esc(n)} <span class="badge">${esc(t('voice.builtin'))}</span></span><button class="ghost" onclick="previewVoice('${esc(n)}')">${esc(t('voice.preview'))}</button></div>`});
  Object.keys(custom).forEach(n=>{
    html+=`<div class="voice"><span class="name">${esc(n)} ${def===n?`<span class="badge ok">${esc(t('voice.default'))}</span>`:''}</span><span class="path">${esc(custom[n])}</span>
    <button class="ghost" onclick="previewVoice('${esc(n)}')">${esc(t('voice.preview'))}</button>
    <button class="ghost" onclick="setDefault('${esc(n)}')">${esc(t('voice.setDefault'))}</button>
    <button class="danger" onclick="deleteVoice('${esc(n)}')">${esc(t('voice.delete'))}</button></div>`;
  });
  list.innerHTML=html||`<div class="hint">${esc(t('voice.empty'))}</div>`;
}
async function loadVoices(){try{renderVoices(await api('/api/tts/spks'))}catch(e){toast(e.message)}}
function previewVoice(name){const a=$('preview');a.src='/api/tts/synthesize?text='+encodeURIComponent('你好，这是试听。')+'&voice='+encodeURIComponent(name||'');a.play().catch(()=>{})}
async function setDefault(name){try{await api('/api/tts/set_default',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})});toast(t('toast.defaultSet'));loadVoices()}catch(e){toast(e.message)}}
async function deleteVoice(name){if(!confirm(t('toast.confirmDelete',{name})))return;try{await api('/api/tts/delete_voice',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})});loadVoices()}catch(e){toast(e.message)}}
async function uploadVoice(){
  const f=$('voiceFile').files[0], name=$('voiceName').value.trim();
  const text=$('voiceText').value.trim();
  if(!f)return toast(t('toast.selectFile')); if(!name)return toast(t('toast.fillName'));
  const b64=await new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(r.result);r.onerror=rej;r.readAsDataURL(f)});
  try{
    const up=await api('/api/tts/upload',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename:f.name,data:b64})});
    await api('/api/tts/save_voice',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,path:up.path,text})});
    toast(t('toast.voiceSaved')); $('voiceName').value=''; $('voiceText').value=''; loadVoices(); previewVoice(name);
  }catch(e){toast(e.message)}
}

// ── 音色页签跟随 TTS 后端：只有千问3生效时才显示（其他后端没有克隆音色概念） ──
function updateVoiceTab(override){
  const btn=$('tabBtnVoice'); if(!btn)return;
  // 优先读下拉框当前值：避免 3 秒轮询 renderState 用旧 CONFIG 把页签刷回去
  const sel=$('tts_backend');
  const b=(((override!=null?override:(sel?sel.value:((CONFIG&&CONFIG.tts&&CONFIG.tts.backend)||'auto'))))+'').toLowerCase();
  let show;
  if(b==='auto'){
    const o=(STATE&&STATE.tts_order)||[];      // 未拿到状态时先按显示处理，避免闪烁
    show=!o.length||o[0]==='qwen3';
  }else{
    show=(b==='qwen3');
  }
  btn.style.display=show?'':'none';
  if(!show&&btn.classList.contains('active'))switchTab('monitor');
}
// —— TTS 设备多选（CUDA:i 对应第 i 个 Qwen3 worker，端口 5289+i）——
let TTS_DEVS=[];
function fmtMB(mb){return mb>=1024?(mb/1024).toFixed(1)+'G':mb+'M'}
function ttsDevOptions(){
  const o=[];
  const gpus=((STATE&&STATE.hardware&&STATE.hardware.gpus)||[]);
  gpus.forEach((g,i)=>{
    const short=(g.name||('GPU'+i)).replace('NVIDIA GeForce ','').replace('NVIDIA ','');
    o.push({v:'cuda:'+i,n:'CUDA:'+i,
      m:short+(g.free_mb!=null?' · 空闲 '+fmtMB(g.free_mb):'')});
  });
  o.push({v:'cpu',n:'CPU',m:''});
  return o;
}
function renderTtsDevices(sel){
  const box=$('tts_devices'); if(!box)return;
  if(sel&&sel.length)TTS_DEVS=sel.filter(s=>typeof s==='string');
  const opts=ttsDevOptions();
  const sig=opts.map(o=>o.v).join(',');
  if(box.dataset.sig===sig&&box.querySelector('input'))return;  // 硬件没变不重画，防止勾选被轮询冲掉
  box.dataset.sig=sig;
  let pick=TTS_DEVS.filter(v=>opts.some(o=>o.v===v));
  if(!pick.length)pick=[opts[0].v];  // 默认勾第 1 个：有 GPU 勾第 1 张卡，否则 CPU
  box.innerHTML=opts.map(o=>'<label class="dev-chip" title="'+esc(o.n+(o.m?' · '+o.m:''))+'">'
    +'<input type="checkbox" value="'+o.v+'"'+(pick.includes(o.v)?' checked':'')+' onchange="onTtsDevChange()">'
    +'<span class="tick"></span><span class="dev-name">'+esc(o.n)+'</span>'
    +(o.m?'<span class="dev-meta">'+esc(o.m)+'</span>':'')+'</label>').join('');
}
function collectTtsDevices(){
  const v=[...document.querySelectorAll('#tts_devices input:checked')].map(i=>i.value);
  if(v.length)return v;
  const g=((STATE&&STATE.hardware&&STATE.hardware.gpus)||[]).length;
  return [g?'cuda:0':'cpu'];   // 一个都没勾时兜底勾第 1 个
}
// 设备勾选变动：自动保存 + 居中弹窗提示重启（与后端切换一致）
async function onTtsDevChange(){
  const box=$('tts_devices');
  if(!box.querySelector('input:checked')){   // 至少要留一个设备
    const f=box.querySelector('input'); if(f)f.checked=true;
    toast(t('toast.ttsDevMin')); return;
  }
  TTS_DEVS=collectTtsDevices();
  try{
    await api('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({patch:{tts:{devices:TTS_DEVS}}})});
    renderTtsChange();
  }catch(e){toast(e.message)}
}
function fillConfig(c){
  CONFIG=c;
  $('llm_prompt').value=c.llm.prompt_prefix||'';
  $('llm_voice_prefix').value=c.llm.voice_prefix!=null?c.llm.voice_prefix:'【语音消息】';
  $('llm_timeout').value=c.llm.timeout||300;
  $('wake_active').value=c.wake.active_sec||10;
  $('wake_words').value=(c.wake.wake_words||[]).join(', ');
  $('wake_barge').value=(c.wake.barge_words||[]).join(', ');
  $('asr_backend').value=c.asr.backend||'sensevoice';
  $('asr_device').value=c.asr.device||'cpu';
  $('audio_silence').value=c.audio.silence_sec||1.2;
  $('tts_backend').value=c.tts.backend||'edge';
  renderTtsDevices(c.tts.devices||[]);
  // 基线只记一次（页面加载时的配置=服务本次启动所用）；重启后页面重载自然重置
  if(!TTS_BASELINE)TTS_BASELINE={backend:c.tts.backend||'edge',devices:(c.tts.devices||[]).slice()};
  if(c.runtime&&c.runtime.config_file)$('configPath').textContent=c.runtime.config_file;
  updateVoiceTab();
  renderTtsChange();   // 恢复默认/保存后重新评估变更提示
}
async function loadConfig(){try{fillConfig(await api('/api/config'))}catch(e){toast(e.message)}}
async function resetDefaults(){
  if(!confirm(t('toast.confirmReset')))return;
  try{fillConfig(await api('/api/config/defaults'));toast(t('toast.defaultsFilled'))}catch(e){toast(e.message)}
}
async function saveConfig(){
  const patch={
    llm:{prompt_prefix:$('llm_prompt').value,voice_prefix:$('llm_voice_prefix').value,timeout:+$('llm_timeout').value},
    wake:{active_sec:+$('wake_active').value,wake_words:$('wake_words').value.split(/[,，]/).map(s=>s.trim()).filter(Boolean),barge_words:$('wake_barge').value.split(/[,，]/).map(s=>s.trim()).filter(Boolean)},
    asr:{backend:$('asr_backend').value,device:$('asr_device').value},
    audio:{silence_sec:+$('audio_silence').value},
    tts:(()=>{const p={backend:$('tts_backend').value};
      // 硬件未知时不写 devices：避免页面刚加载只有 CPU 芯片就被存成 ['cpu']
      const g=((STATE&&STATE.hardware&&STATE.hardware.gpus)||[]).length;
      if(g||TTS_DEVS.length)p.devices=collectTtsDevices();
      return p})()
  };
  try{const r=await api('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({patch})});toast(r.restart_required?t('toast.savedRestart'):t('toast.saved'));loadConfig()}catch(e){toast(e.message)}
}
async function loadLogs(){try{const r=await api('/api/logs?lines=160');$('logs').textContent=r.text||'(空)'}catch(e){$('logs').textContent=e.message}}
async function loadAutostart(){
  const box=$('autostart');
  try{const r=await api('/api/autostart');box.checked=!!r.enabled;box.disabled=!r.supported}
  catch(e){box.disabled=true}
}
async function setAutostart(on){
  try{await api('/api/autostart',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({enabled:on})});toast(on?t('toast.autostartOn'):t('toast.autostartOff'))}
  catch(e){toast(e.message)}
  loadAutostart();
}
async function restartService(){
  if(!confirm(t('toast.confirmRestart')))return;
  restartServiceCore();
}
function restartServiceCore(){
  api('/api/restart',{method:'POST'}).then(()=>{
    toast(t('toast.restarting'));
    let n=0;
    (async function poll(){
      while(n++<30){
        try{const r=await fetch('/healthz');if(r.ok){location.reload();return}}catch(e){}
        await new Promise(s=>setTimeout(s,4000));
      }
      toast(t('toast.restartTimeout'));
    })();
  }).catch(e=>toast(e.message));
}
// 切换 TTS 后端：立即联动音色页 + 自动保存 + 居中弹窗提示重启
async function onTtsBackendChange(){
  updateVoiceTab();
  try{
    await api('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({patch:{tts:{backend:$('tts_backend').value}}})});
    renderTtsChange();
  }catch(e){toast(e.message)}
}

// —— TTS 变更提示：改动后在下方列出差异 + 所需下载 + 橙色重启预警 ——
// 基线 = 页面加载时（即服务本次启动所用）的配置，重启后页面重载自动归零
let TTS_BASELINE=null;
let TTS_MODELS={};
const TTS_NAME={qwen3:'Qwen3',cosyvoice:'CosyVoice',edge:'EdgeTTS',auto:'自动'};
function renderTtsChange(){
  const box=$('ttsChangeNote'); if(!box)return;
  const base=TTS_BASELINE;
  if(!base){box.classList.add('hidden');return}
  const nb=$('tts_backend').value;
  const ob=base.backend||'edge';
  const od=(base.devices||[]).slice().sort().join(',');
  const nd=TTS_DEVS.slice().sort().join(',');
  const lines=[];
  if(ob!==nb){
    lines.push(t('ttsChange.backend')+'：'+esc(TTS_NAME[ob]||ob)+' → <b>'+esc(TTS_NAME[nb]||nb)+'</b>');
    const need={qwen3:'2.4G',cosyvoice:'5.4G'}[nb];
    if(need){
      const dl=TTS_MODELS[nb]||{};
      if(dl.downloaded){
        lines.push(t('ttsChange.modelReady')+'（'+esc(need)+'）');
      }else if(DL_STATE.state==='downloading'&&DL_STATE.backend===nb){
        lines.push('<span id="ttsDlLine">'+esc(dlText(DL_STATE))+'</span>');
      }else{
        lines.push(t('ttsChange.modelNeed')+'：<b>'+esc(need)+'</b> '
          +'<button class="ghost" onclick="downloadTtsModel(\''+nb+'\')">'
          +esc(t('ttsChange.download'))+'</button>');
      }
    }else{
      lines.push(t('ttsChange.modelReady')+'（EdgeTTS，0 下载）');
    }
  }
  if(od!==nd){
    lines.push(t('ttsChange.devices')+'：'+esc(od||'—')+' → <b>'+esc(nd||'—')+'</b>');
  }
  if(!lines.length){box.classList.add('hidden');box.innerHTML='';return}
  box.classList.remove('hidden');
  box.innerHTML='<div class="tts-change"><div>'+lines.join('<br>')+'</div>'
    +'<div class="warn">⚠ '+esc(t('ttsChange.warn'))
    +'<button class="ghost" style="margin-left:auto;white-space:nowrap" onclick="restartServiceCore()">'+esc(t('ttsChange.restart'))+'</button></div></div>';
}
async function loadTtsModels(){
  try{TTS_MODELS=await api('/api/tts/models')}catch(e){TTS_MODELS={}}
  renderTtsBackendOptions();   // 模型状态到位后刷新下拉框标注
}
// 后端下拉框动态标注：已就绪 / 需下载 xxG / 免下载
function renderTtsBackendOptions(){
  const sel=$('tts_backend'); if(!sel)return;
  const cur=sel.value;
  const st=(b)=>{const m=TTS_MODELS[b];return m?!!m.downloaded:null};
  const key=(b)=>{
    if(b==='edge')return 'ttsOpt.edge';
    const s=st(b);
    if(s===true)return b==='qwen3'?'ttsOpt.qwen3Ready':'ttsOpt.cosyReady';
    if(s===false)return b==='qwen3'?'ttsOpt.qwen3Need':'ttsOpt.cosyNeed';
    return b==='qwen3'?'ttsOpt.qwen3':'ttsOpt.cosy';
  };
  sel.innerHTML=['qwen3','cosyvoice','edge']
    .map(v=>'<option value="'+v+'">'+esc(t(key(v)))+'</option>').join('');
  if(cur)sel.value=cur;
}
// —— 模型下载（傻瓜式：点按钮后台下，进度轮询，下完即就绪）——
let DL_STATE={state:'idle',backend:null};
let DL_TIMER=null;
function dlText(st){
  const g=(mb)=>((mb||0)/1024).toFixed(1)+'G';
  return t('ttsChange.downloading')+'：'+g(st.target_mb)+' / 约 '+g(st.expect_mb);
}
async function refreshDl(){
  try{DL_STATE=await api('/api/tts/download')}catch(e){return}
  if(DL_STATE.state==='downloading'){
    const line=document.getElementById('ttsDlLine');
    if(line)line.textContent=dlText(DL_STATE);
    if(!DL_TIMER)DL_TIMER=setInterval(refreshDl,2500);
  }else{
    if(DL_TIMER){clearInterval(DL_TIMER);DL_TIMER=null}
    if(DL_STATE.state==='done'){
      toast(t('ttsChange.dlDone'));
      const b=DL_STATE.backend;
      if(b)TTS_MODELS[b]=Object.assign({},TTS_MODELS[b],{downloaded:true});
      renderTtsBackendOptions();   // 下拉框标注立刻变「已就绪」
      renderTtsChange();
    }else if(DL_STATE.state==='error'){
      toast(t('ttsChange.dlErr')+'：'+(DL_STATE.error||''));
      renderTtsChange();
    }
  }
}
async function downloadTtsModel(b){
  try{
    await api('/api/tts/download',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({backend:b})});
    DL_STATE={state:'downloading',backend:b,target_mb:0,expect_mb:0};
    renderTtsChange(); refreshDl();
  }catch(e){toast(e.message)}
}

// —— 音量门限：直接在麦克风音量图上拖线调整（两条彩色线）——
// 绿线=讲话门限（onset_rms，唤醒后 VAD 切句用）
// 橙线=打断门限（barge_min_rms，播放期间打断词检测的音量门槛）
// 唤醒走 KWS 关键词模型概率判定，没有音量门限线
let MIC_DATA=null;                       // 最近一次 /api/monitor 数据
let MIC=null;                            // {geom, lines:[{kind,pct,color}]}
const GATE={dragging:false,kind:'mic',value:1000};  // 拖动中的本地门限
const GATE_COLORS={mic:'#22c55e',barge:'#f97316'};
function gateValueFromY(y,kind){
  const g=MIC&&MIC.geom; if(!g)return null;
  const pct=g.yMax*(1-(y-g.pad.t)/g.ih);          // 像素 → 满幅百分比
  const v=Math.round(pct*32768/100/50)*50;        // → int16 刻度，50 步进
  const lim=kind==='barge'?[0,32767]:[100,20000];
  return Math.max(lim[0],Math.min(lim[1],v));
}
function drawMicChart(){
  const d=MIC_DATA; if(!d)return;
  const onset=GATE.dragging&&GATE.kind==='mic'?GATE.value:Math.round(d.mic_gate||0);
  const barge=GATE.dragging&&GATE.kind==='barge'?GATE.value:Math.round(d.barge_gate||0);
  const base=(d.ts||0)-30;
  // Y 轴固定 0–100%（满幅）：门限线位置绝对、拖动手感线性
  const onsetPct=onset*100/32768, bargePct=barge*100/32768;
  const geom=chart($('cvMic'),[{color:'#22d3ee',
    points:(d.mic_levels||[]).map(p=>[p[0]-base,Math.min(p[1]*100,100)])}],
    {xMin:0,xMax:30,yMax:100,noPad:true,
     hlines:[{v:onsetPct,color:GATE_COLORS.mic},{v:bargePct,color:GATE_COLORS.barge}],
     fmt:v=>(v>=10?Math.round(v):v.toFixed(1))+'%'});
  MIC={geom,lines:[
    {kind:'mic',pct:onsetPct,color:GATE_COLORS.mic},
    {kind:'barge',pct:bargePct,color:GATE_COLORS.barge}]};
  drawGateHandles(geom);
}
function drawGateHandles(geom){
  // 样式：深色半透明小标签 + 彩色描边/文字（比实色块低调，不抢曲线视觉）
  const ctx=$('cvMic').getContext('2d');
  ctx.save();
  ctx.font='bold 11px sans-serif';
  const h=20;
  const items=MIC.lines.map(l=>{
    const val=Math.round(l.pct*32768/100/50)*50;
    const label=(l.kind==='mic'?t('gate.speech')+' ':t('gate.barge')+' ')+val;
    const w=ctx.measureText(label).width+26;   // 左侧留彩色圆点
    const y=geom.pad.t+geom.ih*(1-l.pct/geom.yMax);
    const x=l.kind==='mic'?geom.pad.l+8:geom.pad.l+(geom.iw-w)/2;
    return {l,label,w,h,x,
            yy:Math.max(2,Math.min(geom.h-h-2,y-h/2))};
  });
  MIC.handles=items.map(it=>({kind:it.l.kind,x:it.x,yy:it.yy,w:it.w,h:it.h}));
  items.forEach(it=>{
    ctx.beginPath();
    if(ctx.roundRect)ctx.roundRect(it.x,it.yy,it.w,it.h,10);
    else ctx.rect(it.x,it.yy,it.w,it.h);
    ctx.fillStyle=getComputedStyle(document.documentElement).getPropertyValue('--st-chart-handle-bg').trim()||'rgba(10,14,26,.88)';ctx.fill();
    ctx.strokeStyle=it.l.color;ctx.lineWidth=1.5;ctx.stroke();
    // 左侧彩色小圆点（同时暗示"可拖"）
    ctx.beginPath();
    ctx.arc(it.x+10,it.yy+h/2,3.5,0,Math.PI*2);
    ctx.fillStyle=it.l.color;ctx.fill();
    ctx.fillStyle=it.l.color;ctx.textAlign='left';
    ctx.fillText(it.label,it.x+18,it.yy+14);
  });
  ctx.restore();
}
function setGate(kind,v){
  v=Math.round(v);
  const path=kind==='barge'?'/api/barge_gate':'/api/mic_gate';
  const name=kind==='barge'?t('gate.barge'):t('gate.speech');
  api(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({value:v})})
    .then(r=>{toast(name+' '+Math.round(r.value)+'，'+t('gate.applied'));loadMonitor()})
    .catch(e=>toast(e.message));
}
(function(){
  const cv=$('cvMic');
  // 命中优先级：标签框 > 线（两线重叠时框说了算；框也更好抓）
  const hitHandle=ev=>{
    if(!MIC||!MIC.handles)return null;
    const r=cv.getBoundingClientRect();
    const x=ev.clientX-r.left,y=ev.clientY-r.top;
    for(const h of MIC.handles){
      if(x>=h.x-6&&x<=h.x+h.w+6&&y>=h.yy-6&&y<=h.yy+h.h+6)return h.kind;
    }
    return null;
  };
  const hitLine=ev=>{
    if(!MIC)return null;
    const r=cv.getBoundingClientRect();
    const y=ev.clientY-r.top;
    for(const l of MIC.lines){
      const g=MIC.geom;
      const lineY=g.pad.t+g.ih*(1-l.pct/g.yMax);
      if(Math.abs(y-lineY)<=16)return l.kind;
    }
    return null;
  };
  const pick=ev=>hitHandle(ev)||hitLine(ev);
  cv.addEventListener('pointerdown',ev=>{
    const kind=pick(ev); if(!kind)return;
    GATE.dragging=true;GATE.kind=kind;
    const v=gateValueFromY(ev.clientY-cv.getBoundingClientRect().top,kind);
    if(v!=null)GATE.value=v;
    try{cv.setPointerCapture(ev.pointerId)}catch(_){}  // 合成事件可能无活动指针
    cv.style.cursor='ns-resize';
    ev.preventDefault();
  });
  cv.addEventListener('pointermove',ev=>{
    if(GATE.dragging){
      const v=gateValueFromY(ev.clientY-cv.getBoundingClientRect().top,GATE.kind);
      if(v!=null){GATE.value=v;drawMicChart()}
      return;
    }
    cv.style.cursor=pick(ev)?'ns-resize':'';   // 靠近线或框提示可拖
  });
  cv.addEventListener('pointerup',()=>{
    if(!GATE.dragging)return;
    const kind=GATE.kind;
    GATE.dragging=false;
    setGate(kind,GATE.value);                     // 松手才提交
  });
  cv.addEventListener('pointercancel',()=>{GATE.dragging=false});
})();

let AGENT_STATE = null;
let PROJECT_DIR = '';        // 当前查看的项目目录
let PROJECT_MANUAL = false;  // 用户是否手动选过项目
function fmtTime(ms){ if(!ms) return '--'; try{return new Date(ms).toLocaleString()}catch(_){return '--'} }
function findSession(id){ return (AGENT_STATE&&AGENT_STATE.sessions||[]).find(s=>s.id===id) }
function renderAgentState(d){
  AGENT_STATE=d;
  const ps=$('projectSelect');
  const projs=(d.projects&&d.projects.length)?d.projects:[{directory:d.directory}];
  let pOpts=projs.map(p=>`<option value="${esc(p.directory)}">${esc(p.directory)}</option>`).join('');
  if(d.directory && !projs.some(p=>p.directory===d.directory)){
    pOpts=`<option value="${esc(d.directory)}">${esc(d.directory)}</option>`+pOpts;
  }
  ps.innerHTML=pOpts;
  if(d.directory) ps.value=d.directory;
  const agents=(d.agents||[]).filter(a=>!a.hidden && a.mode!=='subagent');
  const sessions=d.sessions||[], cur=d.current||{};
  const as=$('agentSelect'), ss=$('sessionSelect');
  as.innerHTML=agents.map(a=>`<option value="${esc(a.id)}">${esc(a.name)}${a.mode==='subagent'?' (subagent)':''}</option>`).join('');
  if(cur.agent) as.value=cur.agent;
  let sessionOpts=sessions.map(s=>`<option value="${esc(s.id)}">${esc(s.title)}${s.agent?' · '+esc(s.agent):''}</option>`).join('');
  if(cur.session && !sessions.some(s=>s.id===cur.session)){
    sessionOpts=`<option value="${esc(cur.session)}">${esc(cur.session)}${esc(t('agent.currentConfig'))}</option>`+sessionOpts;
  }
  ss.innerHTML=sessionOpts || `<option value="">${esc(t('agent.noSessions'))}</option>`;
  if(cur.session) ss.value=cur.session;
  const info=findSession(ss.value)||cur.session_info||{};
  const modelName=info.model&&typeof info.model==='object'?(info.model.id||''):(info.model||'');
  $('sessionInfo').textContent=info.title?`${info.title} · Agent: ${info.agent||'--'} · ${t('agent.lblModel')}: ${modelName||'--'}`:t('agent.sessionHint');
  const a=agents.find(x=>x.id===as.value);
  $('agentDesc').textContent=a?(a.description||a.name):t('agent.agentDesc');
  $('agentCurrent').innerHTML=`
    <div class="kv"><span>${esc(t('agent.session'))}</span><span>${esc(cur.session||t('agent.unbound'))}</span></div>
    <div class="kv"><span>${esc(t('agent.lblTitle'))}</span><span>${esc(info.title||'--')}</span></div>
    <div class="kv"><span>Agent</span><span>${esc(cur.agent||info.agent||'--')}</span></div>
    <div class="kv"><span>${esc(t('agent.lblModel'))}</span><span>${esc(modelName||'--')}</span></div>
    <div class="kv"><span>${esc(t('agent.lblLastActive'))}</span><span>${fmtTime(info.updated)}</span></div>
    <div class="kv"><span>${esc(t('agent.lblDir'))}</span><span>${esc(cur.directory||info.directory||d.directory||'--')}</span></div>
    ${d.ok?'':`<div class="hint" style="color:var(--err)">${esc(t('agent.readFailed'))}${esc(d.error||'')}</div>`}`;
}
async function loadAgentState(dir){
  if(dir) PROJECT_DIR=dir;
  const d=PROJECT_DIR||'';
  try{
    const r=await api('/api/agent/state'+(d?'?directory='+encodeURIComponent(d):''));
    renderAgentState(r);
    PROJECT_DIR=r.directory||PROJECT_DIR;
    const cd=(r.current||{}).directory;
    // 绑定的会话属于其他项目时，自动把视图切到那个项目
    if(!PROJECT_MANUAL && cd && cd!==r.directory){
      PROJECT_DIR=cd;
      return loadAgentState(cd);
    }
  }
  catch(e){ toast(e.message); $('agentCurrent').innerHTML='<div class="hint" style="color:var(--err)">'+esc(e.message)+'</div>' }
}
function onSessionChange(){
  const s=findSession($('sessionSelect').value);
  if(s&&s.agent) $('agentSelect').value=s.agent;
  const a=(AGENT_STATE&&AGENT_STATE.agents||[]).find(x=>x.id===$('agentSelect').value);
  const modelName=s&&s.model&&typeof s.model==='object'?(s.model.id||''):(s?s.model:'');
  $('sessionInfo').textContent=s?`${s.title} · Agent: ${s.agent||'--'} · ${t('agent.lblModel')}: ${modelName||'--'}`:t('agent.sessionHint');
  $('agentDesc').textContent=a?(a.description||a.name):t('agent.agentDesc');
}
function onAgentChange(){
  const a=(AGENT_STATE&&AGENT_STATE.agents||[]).find(x=>x.id===$('agentSelect').value);
  $('agentDesc').textContent=a?(a.description||a.name):t('agent.agentDesc');
}
async function applyAgentSelection(){
  const session=$('sessionSelect').value, agent=$('agentSelect').value;
  if(!session) return toast(t('toast.selectSession'));
  if(!agent) return toast(t('toast.selectAgent'));
  try{
    const r=await api('/api/agent/select',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session,agent,apply_agent:true})});
    if(!r.ok) return toast(t('toast.applyFailed')+(r.error||''));
    toast(r.applied?t('toast.boundApplied'):t('toast.boundSaved'));
    loadAgentState();
  }catch(e){toast(e.message)}
}
async function createAgentSession(){
  const agent=$('agentSelect').value, title=$('newSessionTitle').value.trim();
  const directory=$('projectSelect').value||'';
  try{
    const r=await api('/api/agent/new',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({agent,title,directory})});
    if(!r.ok) return toast(t('toast.createFailed')+(r.error||''));
    $('newSessionTitle').value='';
    toast(t('toast.created'));
    loadAgentState();
  }catch(e){toast(e.message)}
}
$('sessionSelect').onchange=onSessionChange;
$('agentSelect').onchange=onAgentChange;
$('projectSelect').onchange=function(){
  PROJECT_MANUAL=true; PROJECT_DIR=this.value;
  loadAgentState(this.value);
};

renderTtsBackendOptions(); loadConfig(); loadVoices(); loadState(); loadAutostart(); loadTtsModels(); refreshDl(); switchTab('monitor');
setInterval(()=>{if(!document.hidden)loadState()},3000);
</script>
</body>
</html>'''


def start_webui(config: Config, port: int = 8765,
                state: RuntimeState | None = None, synth=None,
                preload_report: list[dict] | None = None,
                llm=None, mic=None, vad=None) -> WebUI:
    """启动 Web 管理界面。"""
    ui = WebUI(config, port, state=state, synth=synth,
               preload_report=preload_report, llm=llm, mic=mic, vad=vad)
    ui.start()
    return ui
