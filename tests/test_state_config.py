# -*- coding: utf-8 -*-
"""运行状态、配置持久化测试。"""
import json
import os

from vas import config_store
from vas.config import Config
from vas.state import RuntimeState


class TestRuntimeState:
    def test_record_and_metrics(self):
        st = RuntimeState(path='')
        st.record_turn('你好', '在的', timings={
            'asr_ms': 100, 'llm_first_ms': 200,
            'tts_first_ms': 300, 'total_ms': 800})
        st.record_turn('再见', '拜拜', interrupted=True, timings={
            'asr_ms': 120, 'llm_first_ms': 220,
            'tts_first_ms': 320, 'total_ms': 900})
        m = st.metrics()
        assert m['turns'] == 2
        assert m['interrupts'] == 1
        assert m['asr_ms']['avg'] == 110.0
        assert m['total_ms']['p95'] >= 800

    def test_snapshot_shape(self):
        st = RuntimeState(path='')
        st.set_models({'tts': {'ok': True}})
        st.set_services({'webui': {'online': True}})
        st.add_event('启动')
        snap = st.snapshot()
        assert snap['models']['tts']['ok']
        assert snap['services']['webui']['online']
        assert snap['events'][0]['text'] == '启动'

    def test_persistence_and_clear(self, tmp_path):
        path = str(tmp_path / 'history.jsonl')
        st = RuntimeState(path=path)
        st.record_turn('持久化', '好的', timings={'asr_ms': 50})
        assert os.path.isfile(path)
        st2 = RuntimeState(path=path)
        assert st2.recent_turns()[0]['user'] == '持久化'
        st2.clear()
        assert not os.path.exists(path)
        assert st2.recent_turns() == []

    def test_bad_lines_are_ignored(self, tmp_path):
        path = tmp_path / 'history.jsonl'
        path.write_text('not-json\n{"ts": 1, "user": "ok", "timings": {}}\n')
        st = RuntimeState(path=str(path))
        assert st.recent_turns()[0]['user'] == 'ok'


class TestConfigStore:
    def test_save_and_load(self, tmp_path, monkeypatch):
        cfg_path = tmp_path / 'config.json'
        monkeypatch.setattr(config_store, 'CONFIG_PATH', str(cfg_path))
        monkeypatch.setenv('VAS_AUTOTUNE', '0')
        config_store.save_patch({
            'llm': {'prompt_prefix': '语音专用提示词'},
            'wake': {'wake_words': ['小迪', '贾维斯']},
        })
        data = json.loads(cfg_path.read_text(encoding='utf-8'))
        assert data['llm']['prompt_prefix'] == '语音专用提示词'
        cfg = Config.load()
        assert cfg.llm.prompt_prefix == '语音专用提示词'
        assert cfg.wake.wake_words == ['小迪', '贾维斯']

    def test_whitelist_filters_unknown(self, tmp_path, monkeypatch):
        cfg_path = tmp_path / 'config.json'
        monkeypatch.setattr(config_store, 'CONFIG_PATH', str(cfg_path))
        config_store.save_patch({'llm': {'evil': 1, 'timeout': 12}})
        data = json.loads(cfg_path.read_text(encoding='utf-8'))
        assert 'evil' not in data['llm']
        assert data['llm']['timeout'] == 12

    def test_type_coercion(self, tmp_path, monkeypatch):
        cfg_path = tmp_path / 'config.json'
        monkeypatch.setattr(config_store, 'CONFIG_PATH', str(cfg_path))
        monkeypatch.setenv('VAS_AUTOTUNE', '0')
        config_store.save_patch({'wake': {'wake_words': '小迪，贾维斯'}})
        cfg = Config.load()
        assert cfg.wake.wake_words == ['小迪', '贾维斯']

    def test_tts_order_recomputed_from_file(self, tmp_path, monkeypatch):
        cfg_path = tmp_path / 'config.json'
        monkeypatch.setattr(config_store, 'CONFIG_PATH', str(cfg_path))
        monkeypatch.setenv('VAS_AUTOTUNE', '0')
        config_store.save_patch({'tts': {'backend': 'auto',
                                         'priority': 'latency'}})
        cfg = Config.load()
        assert cfg.runtime.tts_order[0] == 'cosyvoice'

    def test_clear(self, tmp_path, monkeypatch):
        cfg_path = tmp_path / 'config.json'
        monkeypatch.setattr(config_store, 'CONFIG_PATH', str(cfg_path))
        config_store.save_patch({'llm': {'timeout': 3}})
        assert cfg_path.exists()
        config_store.clear()
        assert not cfg_path.exists()
