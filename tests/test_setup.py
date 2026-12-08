# -*- coding: utf-8 -*-
"""一键准备（vas/setup.py）测试：模型检查、下载编排、链路自检。

所有下载都被替换/模拟，不产生真实网络请求。
"""
import logging
import os
import tarfile

import pytest

from vas import setup
from vas.config import Config

LOG = logging.getLogger('test-setup')


def _cfg(tmp_path) -> Config:
    cfg = Config()
    cfg.asr.sensevoice_model = str(tmp_path / 'sensevoice')
    cfg.asr.whisper_model = str(tmp_path / 'whisper')
    cfg.wake.kws_dir = str(tmp_path / 'kws')
    return cfg


def _mk_sensevoice(path):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'model.pt'), 'wb') as f:
        f.write(b'x')
    with open(os.path.join(path, 'configuration.json'), 'w') as f:
        f.write('{}')


def _mk_kws(path):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'tokens.txt'), 'w') as f:
        f.write('a b\n')
    with open(os.path.join(path, 'encoder-epoch-12-avg-2-chunk-16-left-64.onnx'),
              'wb') as f:
        f.write(b'x')


# ─────────────────────────── 模型检查 ───────────────────────────

class TestModelCheck:
    def test_sensevoice_missing(self, tmp_path):
        st = setup.check_sensevoice(_cfg(tmp_path))
        assert st.required and not st.exists

    def test_sensevoice_present(self, tmp_path):
        cfg = _cfg(tmp_path)
        _mk_sensevoice(cfg.asr.sensevoice_model)
        assert setup.check_sensevoice(cfg).exists

    def test_sensevoice_partial_missing(self, tmp_path):
        cfg = _cfg(tmp_path)
        os.makedirs(cfg.asr.sensevoice_model)
        with open(os.path.join(cfg.asr.sensevoice_model, 'model.pt'), 'wb') as f:
            f.write(b'x')        # 缺 configuration.json → 视为不完整
        assert not setup.check_sensevoice(cfg).exists

    def test_kws_missing(self, tmp_path):
        st = setup.check_kws(_cfg(tmp_path))
        assert st.required and not st.exists

    def test_kws_present(self, tmp_path):
        cfg = _cfg(tmp_path)
        _mk_kws(cfg.wake.kws_dir)
        assert setup.check_kws(cfg).exists

    def test_kws_int8_only_not_counted(self, tmp_path):
        cfg = _cfg(tmp_path)
        os.makedirs(cfg.wake.kws_dir)
        with open(os.path.join(cfg.wake.kws_dir, 'tokens.txt'), 'w') as f:
            f.write('x')
        with open(os.path.join(cfg.wake.kws_dir, 'encoder-epoch-1.int8.onnx'),
                  'wb') as f:
            f.write(b'x')
        assert not setup.check_kws(cfg).exists

    def test_kws_not_required_when_vad_asr(self, tmp_path):
        cfg = _cfg(tmp_path)
        cfg.wake.backend = 'vad_asr'
        assert not setup.check_kws(cfg).required

    def test_whisper_optional_by_default(self, tmp_path):
        st = setup.check_whisper(_cfg(tmp_path))
        assert not st.required and not st.exists

    def test_whisper_required_with_fallback(self, tmp_path):
        cfg = _cfg(tmp_path)
        cfg.asr.fallback = True
        assert setup.check_whisper(cfg).required

    def test_check_models_covers_all(self, tmp_path):
        keys = {s.key for s in setup.check_models(_cfg(tmp_path))}
        assert keys == {'sensevoice', 'kws', 'whisper'}


# ─────────────────────────── 下载编排 ───────────────────────────

class TestEnsureModels:
    def test_downloads_missing(self, tmp_path, monkeypatch):
        cfg = _cfg(tmp_path)

        def fake_sv(c, log):
            _mk_sensevoice(c.asr.sensevoice_model)
            return True, ''

        def fake_kws(c, log):
            _mk_kws(c.wake.kws_dir)
            return True, ''

        monkeypatch.setitem(setup.DOWNLOADERS, 'sensevoice', fake_sv)
        monkeypatch.setitem(setup.DOWNLOADERS, 'kws', fake_kws)
        statuses = setup.ensure_models(cfg, assume_yes=True, log=LOG)
        assert all(s.exists for s in statuses if s.required)
        assert any(s.downloaded for s in statuses)

    def test_skipped_when_present(self, tmp_path, monkeypatch):
        cfg = _cfg(tmp_path)
        _mk_sensevoice(cfg.asr.sensevoice_model)
        _mk_kws(cfg.wake.kws_dir)
        called = []
        monkeypatch.setitem(
            setup.DOWNLOADERS, 'sensevoice',
            lambda c, log: called.append('sv') or (True, ''))
        setup.ensure_models(cfg, assume_yes=True, log=LOG)
        assert not called

    def test_declined_marks_detail(self, tmp_path, monkeypatch):
        cfg = _cfg(tmp_path)
        called = []
        monkeypatch.setitem(
            setup.DOWNLOADERS, 'sensevoice',
            lambda c, log: called.append('sv') or (True, ''))
        statuses = setup.ensure_models(cfg, assume_yes=False, log=LOG)
        assert not called
        bad = [s for s in statuses if s.required and not s.exists]
        assert bad and all(s.detail for s in bad)

    def test_download_failure_reported(self, tmp_path, monkeypatch):
        cfg = _cfg(tmp_path)
        monkeypatch.setitem(
            setup.DOWNLOADERS, 'sensevoice',
            lambda c, log: (False, '网络不可用'))
        monkeypatch.setitem(setup.DOWNLOADERS, 'kws',
                            lambda c, log: (False, '网络不可用'))
        statuses = setup.ensure_models(cfg, assume_yes=True, log=LOG)
        sv = next(s for s in statuses if s.key == 'sensevoice')
        assert not sv.exists and not sv.downloaded
        assert '网络不可用' in sv.detail

    def test_auto_download_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv('VAS_SETUP_AUTO', '0')
        assert setup._auto_download(_cfg(tmp_path)) is False
        monkeypatch.setenv('VAS_SETUP_AUTO', '1')
        assert setup._auto_download(_cfg(tmp_path)) is True


# ─────────────────────────── GitHub 回落下载 ───────────────────────────

def _make_fake_kws_tarball(tmp_path, arcname):
    """构造一个假的 KWS tar.bz2 安装包（顶层目录名可指定）。"""
    stage = tmp_path / 'stage'
    inner = stage / arcname
    _mk_kws(str(inner))
    tar_path = tmp_path / 'kws.tar.bz2'
    with tarfile.open(tar_path, 'w:bz2') as tf:
        tf.add(inner, arcname=arcname)
    return tar_path


class TestKwsGithubFallback:
    def test_extract_into_target(self, tmp_path, monkeypatch):
        cfg = _cfg(tmp_path)
        tar_path = _make_fake_kws_tarball(
            tmp_path, os.path.basename(cfg.wake.kws_dir))
        monkeypatch.setattr(setup, '_ensure_modelscope', lambda log: False)
        monkeypatch.setattr(
            setup, '_url_download',
            lambda url, dest, timeout=300: __import__(
                'shutil').copyfile(str(tar_path), dest))
        ok, err = setup.download_kws(cfg, LOG)
        assert ok, err
        assert setup.check_kws(cfg).exists

    def test_renamed_when_dir_mismatch(self, tmp_path, monkeypatch):
        cfg = _cfg(tmp_path)     # kws_dir 名为 'kws'，包内目录名不同
        tar_path = _make_fake_kws_tarball(
            tmp_path, 'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01')
        monkeypatch.setattr(setup, '_ensure_modelscope', lambda log: False)
        monkeypatch.setattr(
            setup, '_url_download',
            lambda url, dest, timeout=300: __import__(
                'shutil').copyfile(str(tar_path), dest))
        ok, err = setup.download_kws(cfg, LOG)
        assert ok, err
        assert setup.check_kws(cfg).exists

    def test_both_urls_fail(self, tmp_path, monkeypatch):
        cfg = _cfg(tmp_path)
        monkeypatch.setattr(setup, '_ensure_modelscope', lambda log: False)

        def fail(url, dest, timeout=300):
            raise OSError('connection refused')

        monkeypatch.setattr(setup, '_url_download', fail)
        ok, err = setup.download_kws(cfg, LOG)
        assert not ok and '下载失败' in err


# ─────────────────────────── 依赖检查 ───────────────────────────

class TestDeps:
    def test_reports_missing_with_fix(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            setup, '_has_module',
            lambda name: name in ('numpy', 'webrtcvad', 'sherpa_onnx',
                                  'funasr'))
        cfg = _cfg(tmp_path)
        cfg.runtime.tts_order = ['edge']
        items = setup.check_python_deps(cfg)
        errs = {it.name: it for it in items if it.level == 'error'}
        assert '依赖 edge-tts' in errs and errs['依赖 edge-tts'].fix
        oks = {it.name for it in items if it.level == 'ok'}
        assert '依赖 funasr' in oks and '依赖 sherpa-onnx' in oks

    def test_all_present(self, tmp_path, monkeypatch):
        monkeypatch.setattr(setup, '_has_module', lambda name: True)
        cfg = _cfg(tmp_path)
        cfg.runtime.tts_order = ['edge']
        items = setup.check_python_deps(cfg)
        assert all(it.level == 'ok' for it in items)


# ─────────────────────────── 链路自检 ───────────────────────────

class _Fake:
    """只实现 health() 的假组件。"""

    def __init__(self, health):
        self._health = health

    def health(self):
        return self._health


def _asr(loaded=False, exists=True):
    return _Fake({'backend': 'fallback', 'backends': [
        {'backend': 'sensevoice', 'exists': exists, 'loaded': loaded}]})


def _synth(*backs):
    return _Fake({'backend': 'fallback', 'backends': list(backs)})


def _llm(exists=True, session='ses_x'):
    return _Fake({'backend': 'opencode-cli', 'exists': exists,
                  'session': session})


class TestChainReport:
    def test_all_ok(self, tmp_path):
        kws = _Fake({'backend': 'sherpa-kws', 'loaded': True})
        items = setup.chain_report(
            _cfg(tmp_path), asr=_asr(loaded=True), kws=kws,
            synth=_synth({'backend': 'qwen3-http', 'online': True}),
            llm=_llm())
        assert setup.format_report(items)
        assert not setup.report_has_error(items)

    def test_asr_missing_is_error(self, tmp_path):
        items = setup.chain_report(
            _cfg(tmp_path), asr=_asr(loaded=False, exists=False))
        asr_item = next(i for i in items if i.name == '识别')
        assert asr_item.level == 'error' and asr_item.fix
        assert setup.report_has_error(items)

    def test_asr_exists_but_load_failed(self, tmp_path):
        items = setup.chain_report(
            _cfg(tmp_path), asr=_asr(loaded=False, exists=True))
        assert next(i for i in items if i.name == '识别').level == 'error'

    def test_kws_none_warns_not_error(self, tmp_path):
        items = setup.chain_report(
            _cfg(tmp_path), asr=_asr(loaded=True), kws=None,
            synth=_synth({'backend': 'edge-tts', 'available': True}),
            llm=_llm())
        wake = next(i for i in items if i.name == '唤醒')
        assert wake.level == 'warn'
        assert not setup.report_has_error(items)

    def test_tts_pool_with_online_worker(self, tmp_path):
        pool = {'backend': 'qwen3-pool',
                'workers': [{'backend': 'qwen3-http', 'online': False},
                            {'backend': 'qwen3-http', 'online': True}]}
        items = setup.chain_report(_cfg(tmp_path), synth=_synth(pool))
        assert next(i for i in items if i.name == '播报').level == 'ok'

    def test_tts_all_offline_is_error(self, tmp_path):
        items = setup.chain_report(
            _cfg(tmp_path),
            synth=_synth({'backend': 'qwen3-http', 'online': False}))
        assert next(i for i in items if i.name == '播报').level == 'error'

    def test_edge_only_ok(self, tmp_path):
        items = setup.chain_report(
            _cfg(tmp_path), synth=_synth({'backend': 'edge-tts',
                                          'available': True}))
        tts = next(i for i in items if i.name == '播报')
        assert tts.level == 'ok' and '联网' in tts.detail

    def test_llm_missing_cli_is_error(self, tmp_path):
        items = setup.chain_report(_cfg(tmp_path), llm=_llm(exists=False))
        llm_item = next(i for i in items if i.name == '会话')
        assert llm_item.level == 'error' and 'OpenCode' in llm_item.fix

    def test_llm_no_session_is_error(self, tmp_path):
        items = setup.chain_report(_cfg(tmp_path), llm=_llm(session=''))
        assert next(i for i in items if i.name == '会话').level == 'error'

    def test_mic_item_placed_first(self, tmp_path):
        mic = setup.ChainItem('麦克风', 'ok', '收音正常')
        items = setup.chain_report(_cfg(tmp_path), mic_item=mic)
        assert items[0].name == '麦克风'


class TestFormatReport:
    def test_icons_and_fix(self):
        items = [setup.ChainItem('识别', 'error', '没有模型', 'vas setup'),
                 setup.ChainItem('唤醒', 'warn', '回退'),
                 setup.ChainItem('播报', 'ok', 'edge')]
        text = setup.format_report(items)
        assert '❌ 识别' in text and '修复：vas setup' in text
        assert '⚠️' in text and '唤醒' in text
        assert '✅ 播报' in text
        assert setup.report_has_error(items)


class TestSmokeTts:
    def test_success(self):
        from vas.tts.base import AudioClip
        clip = AudioClip(pcm=b'\x00\x00' * 24000, sample_rate=24000)
        synth = _Fake({})
        synth.synthesize = lambda text: clip
        item = setup.smoke_tts(synth)
        assert item.level == 'ok' and '1.0s' in item.detail

    def test_failure(self):
        synth = _Fake({})
        synth.synthesize = lambda text: None
        item = setup.smoke_tts(synth)
        assert item.level == 'error' and item.fix