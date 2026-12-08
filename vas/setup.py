# -*- coding: utf-8 -*-
"""启动一键准备：模型检查 → 自动下载 → 通话链路自检。

面向「普通机器」（没有预装 AI 环境、没有预下载模型）：

- `vas auto` 启动前会自动检查并补齐缺失的语音链路模型，然后逐项校验
  通话链路；识别链路不可用时明确报错退出，而不是带病运行；
- `vas setup` 可单独执行，做一键安装或排障：
    vas setup            检查 + 补模型 + 自检 + 报告
    vas setup --check    只检查不下载
    vas setup --yes      缺模型直接下载，不询问
    vas setup --smoke    追加一次真实 TTS 合成冒烟测试
- 自检结果按 ok/warn/error 逐项给出，并附修复建议。

下载策略与 scripts/download-models.sh 一致：SenseVoice 走 ModelScope
（国内直连、可断点续传），KWS 优先 ModelScope、失败回落 GitHub release
（含 gh-proxy 加速镜像）。交互终端会先询问；systemd 等非交互环境默认
直接下载（可用 VAS_SETUP_AUTO=0/1 覆盖）。
"""
from __future__ import annotations

import glob
import importlib.util
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
from dataclasses import dataclass

SENSEVOICE_MODEL_ID = 'iic/SenseVoiceSmall'
KWS_MODELSCOPE_ID = 'pkufool/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01'
KWS_GITHUB_URL = ('https://github.com/k2-fsa/sherpa-onnx/releases/download/'
                  'kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2')
KWS_PROXY_PREFIX = 'https://gh-proxy.com/'
#: 下载守护线程的汇报间隔（秒）：大模型下载期间定期报已下载体积
_DOWNLOAD_HEARTBEAT_SEC = 15.0
#: 单个下载命令的最长时长（秒）；超时按失败处理
_DOWNLOAD_TIMEOUT_SEC = 3600


# ─────────────────────────── 模型检查 ───────────────────────────

@dataclass
class ModelStatus:
    """一个模型的就绪状态。"""
    key: str            # sensevoice | kws | whisper
    name: str           # 展示名
    path: str           # 目标目录
    required: bool      # 通话链路是否必需
    exists: bool        # 关键文件是否齐全
    size_hint: str = ''
    downloaded: bool = False   # 本次是否新下载完成
    detail: str = ''


def check_sensevoice(cfg) -> ModelStatus:
    """SenseVoice 关键文件：model.pt + configuration.json。"""
    d = os.path.expanduser(cfg.asr.sensevoice_model)
    ok = (os.path.isfile(os.path.join(d, 'model.pt'))
          and os.path.isfile(os.path.join(d, 'configuration.json')))
    return ModelStatus(
        key='sensevoice', name='SenseVoice 识别', path=d,
        required=(cfg.asr.backend or 'sensevoice') != 'whisper',
        exists=ok, size_hint='~900MB')


def check_kws(cfg) -> ModelStatus:
    """KWS 关键文件：tokens.txt + 至少一个非 int8 的 encoder onnx。"""
    d = os.path.expanduser(cfg.wake.kws_dir)
    ok = os.path.isfile(os.path.join(d, 'tokens.txt')) and bool(
        [p for p in glob.glob(os.path.join(d, 'encoder-*.onnx'))
         if '.int8.' not in os.path.basename(p)])
    return ModelStatus(
        key='kws', name='唤醒词 KWS', path=d,
        required=(cfg.wake.backend or 'kws') == 'kws',
        exists=ok, size_hint='~36MB')


def check_whisper(cfg) -> ModelStatus:
    """Whisper 仅在作为主后端或回退时才需要。"""
    needed = cfg.asr.backend == 'whisper' or cfg.asr.fallback
    d = os.path.expanduser(cfg.asr.whisper_model)
    ok = os.path.isdir(d) and bool(os.listdir(d))
    return ModelStatus(
        key='whisper', name='Whisper 识别', path=d,
        required=bool(needed), exists=ok, size_hint='~1.5GB')


def check_models(cfg) -> list[ModelStatus]:
    """检查语音链路全部模型的就绪状态。"""
    return [check_sensevoice(cfg), check_kws(cfg), check_whisper(cfg)]


# ─────────────────────────── 模型下载 ───────────────────────────

def _dir_mb(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total // (1024 * 1024)


def _modelscope_cli() -> str:
    """定位 modelscope 命令：PATH 优先，其次当前解释器同目录（venv）。"""
    cli = shutil.which('modelscope')
    if cli:
        return cli
    cand = os.path.join(os.path.dirname(sys.executable), 'modelscope')
    return cand if os.path.exists(cand) else ''


def _ensure_modelscope(log) -> bool:
    """modelscope 不可用时现装（与 download-models.sh 行为一致）。"""
    if _modelscope_cli():
        return True
    log.info('未找到 modelscope，先通过 pip 安装…')
    try:
        r = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-q', '-U', 'modelscope'],
            capture_output=True, text=True, timeout=600)
    except Exception as e:  # noqa: BLE001
        log.warning('安装 modelscope 失败: %s', str(e)[:120])
        return False
    return r.returncode == 0 and bool(_modelscope_cli())


def _run_download(cmd: list[str], target: str, label: str, log) -> tuple[bool, str]:
    """执行下载命令；期间每 15 秒按目标目录体积报一次进度，避免假死观感。"""
    os.makedirs(target, exist_ok=True)
    stop = threading.Event()

    def _watch():
        while not stop.wait(_DOWNLOAD_HEARTBEAT_SEC):
            log.info('%s进行中… 已下载约 %d MB', label, _dir_mb(target))

    th = threading.Thread(target=_watch, daemon=True, name='dl-heartbeat')
    th.start()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=_DOWNLOAD_TIMEOUT_SEC)
        ok = r.returncode == 0
        err = (r.stderr or r.stdout or '').strip()[-300:]
    except Exception as e:  # noqa: BLE001
        ok, err = False, str(e)[:200]
    finally:
        stop.set()
    return ok, err


def download_sensevoice(cfg, log) -> tuple[bool, str]:
    """ModelScope 下载 SenseVoice（~900MB，断点续传）。"""
    if not _ensure_modelscope(log):
        return False, 'modelscope 不可用且自动安装失败'
    target = os.path.expanduser(cfg.asr.sensevoice_model)
    ok, err = _run_download(
        [_modelscope_cli(), 'download', '--model', SENSEVOICE_MODEL_ID,
         '--local_dir', target],
        target, 'SenseVoice 下载（~900MB）', log)
    if ok and not check_sensevoice(cfg).exists:
        return False, '下载完成但关键文件仍缺失: %s' % err
    return ok, err


def _url_download(url: str, dest: str, timeout: float = 300) -> None:
    """带超时的文件下载（KWS 安装包 ~36MB）。"""
    req = urllib.request.Request(url, headers={'User-Agent': 'vas-setup'})
    with urllib.request.urlopen(req, timeout=timeout) as resp, \
            open(dest, 'wb') as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def _download_kws_github(target: str, log) -> tuple[bool, str]:
    """GitHub release 下载 KWS（失败再走 gh-proxy 镜像），tar.bz2 解压。"""
    root = os.path.dirname(target)
    os.makedirs(root, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix='.tar.bz2', prefix='vas-kws-')
    os.close(fd)
    try:
        last_err = ''
        for url in (KWS_GITHUB_URL, KWS_PROXY_PREFIX + KWS_GITHUB_URL):
            try:
                log.info('下载 KWS 唤醒模型: %s', url)
                _url_download(url, tmp)
                break
            except Exception as e:  # noqa: BLE001
                last_err = str(e)[:120]
                continue
        else:
            return False, 'GitHub 与镜像均下载失败: %s' % last_err
        before = set(os.listdir(root))
        try:
            with tarfile.open(tmp, 'r:bz2') as tf:
                try:
                    tf.extractall(root, filter='data')
                except TypeError:      # Python < 3.12 无 filter 参数
                    tf.extractall(root)
        except (tarfile.TarError, OSError) as e:
            return False, '解压失败: %s' % str(e)[:120]
        # 解压出的顶层目录名与配置不一致时改名对齐（用户可能自定义过 kws_dir）
        new_dirs = [d for d in os.listdir(root) if d not in before]
        want = os.path.basename(target)
        if not os.path.isdir(target) and len(new_dirs) == 1:
            src = os.path.join(root, new_dirs[0])
            if os.path.isdir(src):
                try:
                    os.rename(src, target)
                except OSError as e:
                    return False, '目录改名失败: %s' % str(e)[:120]
        return True, ''
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def download_kws(cfg, log) -> tuple[bool, str]:
    """KWS 唤醒模型：ModelScope 优先，失败回落 GitHub + 镜像。"""
    target = os.path.expanduser(cfg.wake.kws_dir)
    if _ensure_modelscope(log):
        ok, err = _run_download(
            [_modelscope_cli(), 'download', '--model', KWS_MODELSCOPE_ID,
             '--local_dir', target],
            target, 'KWS 唤醒模型下载（~36MB）', log)
        if ok and check_kws(cfg).exists:
            return True, ''
        if not ok:
            log.info('ModelScope 下载 KWS 失败，改走 GitHub: %s', err[:120])
    return _download_kws_github(target, log)


def download_whisper(cfg, log) -> tuple[bool, str]:
    """faster-whisper 回退模型（hf-mirror，可选）。"""
    target = os.path.expanduser(cfg.asr.whisper_model)
    os.makedirs(target, exist_ok=True)
    hf = shutil.which('huggingface-cli') or os.path.join(
        os.path.dirname(sys.executable), 'huggingface-cli')
    if not os.path.exists(hf):
        hf = shutil.which('hf') or os.path.join(
            os.path.dirname(sys.executable), 'hf')
    if not os.path.exists(hf):
        try:
            subprocess.run(
                [sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'],
                capture_output=True, text=True, timeout=600)
        except Exception:  # noqa: BLE001
            pass
        hf = shutil.which('huggingface-cli') or os.path.join(
            os.path.dirname(sys.executable), 'huggingface-cli')
        if not os.path.exists(hf):
            return False, 'huggingface-cli 不可用且自动安装失败'
    env = dict(os.environ, HF_ENDPOINT='https://hf-mirror.com')
    return _run_download(
        [hf, 'download', 'Systran/faster-whisper-medium', '--local-dir', target],
        target, 'Whisper 下载（~1.5GB）', log)


#: 模型 key → 下载函数
DOWNLOADERS = {
    'sensevoice': download_sensevoice,
    'kws': download_kws,
    'whisper': download_whisper,
}


def _auto_download(cfg) -> bool:
    """是否自动下载：VAS_SETUP_AUTO 显式指定优先；否则交互终端询问、无人值守直接下。"""
    v = os.environ.get('VAS_SETUP_AUTO', '').strip().lower()
    if v in ('1', 'true', 'yes', 'y', 'on'):
        return True
    if v in ('0', 'false', 'no', 'n', 'off'):
        return False
    if not sys.stdin.isatty():
        return True           # systemd / 管道：无人值守
    try:
        answer = input('>> 现在下载缺失模型吗？[Y/n] ').strip().lower()
    except (EOFError, OSError):
        return True
    return answer in ('', 'y', 'yes')


def ensure_models(cfg, assume_yes: bool | None = None,
                  log=None) -> list[ModelStatus]:
    """检查并补齐缺失模型，返回最新状态列表。

    assume_yes=None 时按 _auto_download 决定（交互终端询问）。
    下载失败不抛异常：状态里带 detail，由调用方决定退出或降级。
    """
    log = log or logging.getLogger('vas')
    statuses = check_models(cfg)
    missing = [s for s in statuses if s.required and not s.exists]
    if not missing:
        return statuses
    for s in missing:
        log.info('缺失模型: %s（%s，%s）', s.name, s.path, s.size_hint)
    if assume_yes is None:
        assume_yes = _auto_download(cfg)
    if not assume_yes:
        for s in missing:
            s.detail = '未下载（重跑 vas setup 或加 --yes 自动下载）'
        return statuses
    for s in missing:
        fn = DOWNLOADERS.get(s.key)
        if fn is None:
            s.detail = '无对应下载器'
            continue
        try:
            ok, err = fn(cfg, log)
        except Exception as e:  # noqa: BLE001
            ok, err = False, str(e)[:160]
        # 以文件实况为准（下载器可能部分成功）
        s.exists = _recheck(s.key, cfg)
        s.downloaded = bool(ok and s.exists)
        if not s.downloaded:
            s.detail = err or '下载后仍缺失'
            log.error('模型下载失败: %s（%s）', s.name, s.detail)
        else:
            log.info('模型就绪: %s → %s', s.name, s.path)
    return statuses


def _recheck(key: str, cfg) -> bool:
    for s in check_models(cfg):
        if s.key == key:
            return s.exists
    return False


# ─────────────────────────── 依赖检查 ───────────────────────────

def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@dataclass
class ChainItem:
    """链路自检的一项结果。level: ok | warn | error"""
    name: str
    level: str
    detail: str = ''
    fix: str = ''


def check_python_deps(cfg) -> list[ChainItem]:
    """按当前配置检查 Python 依赖，缺什么给什么安装命令。"""
    items: list[ChainItem] = []

    def _dep(mod: str, label: str, why: str, fix: str):
        ok = _has_module(mod)
        items.append(ChainItem('依赖 %s' % label, 'ok' if ok else 'error',
                               '' if ok else why, fix))

    _dep('numpy', 'numpy', '音频处理不可用', 'pip install numpy')
    _dep('webrtcvad', 'webrtcvad', 'VAD 不可用', 'pip install webrtcvad')
    if (cfg.asr.backend or 'sensevoice') != 'whisper':
        _dep('funasr', 'funasr', 'SenseVoice 无法加载',
             'pip install -e ".[asr]"')
    if cfg.asr.backend == 'whisper' or cfg.asr.fallback:
        _dep('faster_whisper', 'faster-whisper', 'Whisper 无法加载',
             'pip install -e ".[asr]"')
    if cfg.wake.backend == 'kws':
        _dep('sherpa_onnx', 'sherpa-onnx', '唤醒词检测不可用',
             'pip install sherpa-onnx')
    if 'edge' in (cfg.runtime.tts_order or []):
        _dep('edge_tts', 'edge-tts', 'EdgeTTS 回退不可用',
             'pip install -e ".[tts]"')
    try:
        from .audio import resolve_backend
        if resolve_backend(cfg.audio.backend) == 'miniaudio':
            _dep('miniaudio', 'miniaudio', '音频 I/O 不可用',
                 'pip install -e ".[cross]"')
    except Exception:  # noqa: BLE001
        pass
    return items


# ─────────────────────────── 链路自检 ───────────────────────────

def check_mic(cfg) -> ChainItem:
    """打开麦克风读几帧，验证收音链路（普通机器最常见的故障点）。"""
    from .audio import make_mic
    from .audio.recorder import frame_rms
    try:
        mic = make_mic(cfg.audio.backend, cfg.audio.sample_rate,
                       cfg.audio.device, cfg.audio.frame_ms)
    except Exception as e:  # noqa: BLE001
        return ChainItem('麦克风', 'error', '无法打开: %s' % str(e)[:100],
                         '检查麦克风连接/权限；VAS_REC_DEV 指定设备')
    try:
        with mic:
            peak = 0.0
            for _ in range(10):      # ~0.3 秒
                frame = mic.read_frame()
                if frame:
                    peak = max(peak, frame_rms(frame))
        if peak <= 0:
            return ChainItem('麦克风', 'warn', '能录音但采到的全是静音',
                             '确认输入设备是否正确（VAS_REC_DEV）')
        return ChainItem('麦克风', 'ok', '收音正常（峰值音量 %.0f）' % peak)
    except Exception as e:  # noqa: BLE001
        return ChainItem('麦克风', 'error', '收音失败: %s' % str(e)[:100],
                         '检查麦克风连接/权限；VAS_REC_DEV 指定设备')
    finally:
        try:
            mic.stop()
        except Exception:  # noqa: BLE001
            pass


def _wake_item(kws) -> ChainItem:
    if kws is None:
        return ChainItem('唤醒', 'warn', 'KWS 不可用，将用 VAD+ASR 回退唤醒（较慢）',
                         '运行 vas setup 修复唤醒模型')
    h = kws.health()
    if h.get('loaded'):
        return ChainItem('唤醒', 'ok', 'KWS 模型已加载')
    return ChainItem('唤醒', 'warn', 'KWS 未加载（%s）' % h.get('model_dir', ''),
                     '运行 vas setup 修复唤醒模型')


def _asr_item(asr) -> ChainItem:
    if asr is None:
        return ChainItem('识别', 'error', 'ASR 未组装', '运行 vas doctor 检查配置')
    backs = asr.health().get('backends') or []
    loaded = [b.get('backend', '?') for b in backs if b.get('loaded')]
    if loaded:
        return ChainItem('识别', 'ok', '已加载: %s' % '、'.join(loaded))
    exists = [b.get('backend', '?') for b in backs if b.get('exists')]
    if exists:
        return ChainItem('识别', 'error', '模型存在但加载失败',
                         '检查依赖与模型完整性；vas doctor 看详情')
    return ChainItem('识别', 'error', '没有可用的 ASR 模型',
                     '运行 vas setup 自动下载')


def _tts_item(synth) -> ChainItem:
    if synth is None:
        return ChainItem('播报', 'error', 'TTS 未组装', '运行 vas doctor 检查配置')
    backs = synth.health().get('backends') or []
    if not backs:
        return ChainItem('播报', 'error', '没有 TTS 后端',
                         '运行 vas doctor 检查配置')
    ok = []
    for b in backs:
        if b.get('online') or b.get('loaded') or b.get('available'):
            ok.append(b)
        elif any(w.get('online') for w in b.get('workers') or []):
            ok.append(b)      # Qwen3 池：有在线 worker 即可用
    if not ok:
        return ChainItem(
            '播报', 'error',
            '没有可用 TTS 后端（%s）' % '、'.join(b.get('backend', '?') for b in backs),
            '启动本地 TTS 服务，或保证联网用 EdgeTTS')
    names = [b.get('backend', '?') for b in ok]
    if names == ['edge-tts']:
        return ChainItem('播报', 'ok', 'edge-tts 云端合成（需联网）')
    return ChainItem('播报', 'ok', '可用后端: %s' % '、'.join(names))


def _llm_item(llm) -> ChainItem:
    if llm is None:
        return ChainItem('会话', 'warn', 'LLM 未组装')
    h = llm.health()
    if not h.get('exists'):
        return ChainItem('会话', 'error', '未找到 opencode-cli',
                         '安装并登录 OpenCode，或设置 OPENCODE_CLI_BIN')
    if not h.get('session'):
        return ChainItem('会话', 'error', 'OpenCode 会话未就绪（服务未启动或未登录？）',
                         '启动 OpenCode 服务，或在 WebUI 绑定会话')
    return ChainItem('会话', 'ok', '会话 %s' % h.get('session'))


def chain_report(cfg, *, asr=None, kws=None, synth=None, llm=None,
                 mic_item: ChainItem | None = None) -> list[ChainItem]:
    """通话链路逐项自检：麦克风 → 唤醒 → 识别 → 播报 → 会话。"""
    items: list[ChainItem] = []
    if mic_item is not None:
        items.append(mic_item)
    items.append(_wake_item(kws))
    items.append(_asr_item(asr))
    items.append(_tts_item(synth))
    items.append(_llm_item(llm))
    return items


def smoke_tts(synth, text: str = '语音自检完成，通话链路正常。') -> ChainItem:
    """真实合成一小句（不播放），验证 TTS 后端端到端可用。"""
    try:
        clip = synth.synthesize(text)
    except Exception as e:  # noqa: BLE001
        return ChainItem('冒烟合成', 'error', str(e)[:100], '检查 TTS 后端')
    if clip is None:
        return ChainItem('冒烟合成', 'error', '所有后端都未能合成',
                         '检查 TTS 后端/网络')
    dur = clip.duration
    clip.cleanup()
    return ChainItem('冒烟合成', 'ok', '合成 %.1fs 音频' % dur)


# ─────────────────────────── 报告输出 ───────────────────────────

_ICONS = {'ok': '✅', 'warn': '⚠️ ', 'error': '❌'}


def format_report(items: list[ChainItem]) -> str:
    lines = []
    for it in items:
        line = '%s %s' % (_ICONS.get(it.level, '?'), it.name)
        if it.detail:
            line += '：%s' % it.detail
        if it.fix and it.level != 'ok':
            line += '\n   修复：%s' % it.fix
        lines.append(line)
    return '\n'.join(lines)


def report_has_error(items: list[ChainItem]) -> bool:
    return any(it.level == 'error' for it in items)