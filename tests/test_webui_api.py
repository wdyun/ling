# -*- coding: utf-8 -*-
"""WebUI API 测试：不加载模型、不访问真实 TTS 服务。"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from types import SimpleNamespace

import pytest

from vas import config_store
from vas.config import Config
from vas.state import RuntimeState
from vas.webui import WebUI


class FakeSynth:
    def health(self):
        return {'backend': 'fake', 'backends': [
            {'name': 'qwen3', 'online': True}]}


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setattr(config_store, 'CONFIG_PATH',
                        str(tmp_path / 'config.json'))
    monkeypatch.setenv('VAS_AUTOTUNE', '0')
    cfg = Config.load()
    state = RuntimeState(path='')
    ui = WebUI(cfg, port=0, state=state, synth=FakeSynth(),
               preload_report=[{'name': 'ASR', 'ok': True, 'ms': 12}])
    ui.start()
    yield ui
    ui.stop()


def _get(ui, path):
    with urllib.request.urlopen(
            'http://127.0.0.1:%d%s' % (ui.port, path), timeout=5) as r:
        return r.status, r.read(), r.headers.get('Content-Type')


def _get_json(ui, path):
    status, body, _ = _get(ui, path)
    assert status == 200
    return json.loads(body)


def _post_json(ui, path, payload):
    req = urllib.request.Request(
        'http://127.0.0.1:%d%s' % (ui.port, path),
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


class TestWebUI:
    def test_healthz(self, ui):
        assert _get_json(ui, '/healthz')['ok'] is True

    def test_state_contains_hardware_and_state(self, ui):
        data = _get_json(ui, '/api/state')
        assert data['pid']
        assert 'hardware' in data
        assert data['state']['turns'] == []

    def test_voices_do_not_load_model(self, ui, monkeypatch):
        called = {'n': 0}

        def boom():
            called['n'] += 1
            raise AssertionError('不应加载本地模型')

        monkeypatch.setattr(ui, '_load_tts_model', boom)
        data = _get_json(ui, '/api/tts/spks')
        assert 'custom' in data and 'default' in data
        assert called['n'] == 0

    def test_config_roundtrip(self, ui, tmp_path):
        r = _post_json(ui, '/api/config', {'patch': {
            'llm': {'prompt_prefix': '新的提示词'},
            'wake': {'wake_words': ['小迪']},
        }})
        assert r['ok']
        data = _get_json(ui, '/api/config')
        assert data['llm']['prompt_prefix'] == '新的提示词'
        assert data['wake']['wake_words'] == ['小迪']
        saved = json.loads((tmp_path / 'config.json').read_text(encoding='utf-8'))
        assert saved['llm']['prompt_prefix'] == '新的提示词'

    def test_config_defaults_endpoint(self, ui):
        """「恢复默认」端点返回代码默认值，不受当前配置影响。"""
        data = _get_json(ui, '/api/config/defaults')
        assert data['llm']['prompt_prefix'] == ''
        assert data['wake']['barge_min_rms'] == 1500.0
        assert isinstance(data['wake']['wake_words'], list)
        assert data['wake']['wake_words']            # 有默认唤醒词
        assert 'runtime' not in data                 # 只含表单可编辑字段

    def test_mic_gate_hot_apply_and_persist(self, ui, tmp_path):
        """唤醒门限：写配置 + 热应用 VAD.rms_gate + 越界钳制。"""
        class FakeVad:
            rms_gate = 1000.0
        ui.vad = FakeVad()
        r = _post_json(ui, '/api/mic_gate', {'value': 2500})
        assert r == {'ok': True, 'value': 2500}
        assert ui.vad.rms_gate == 2500          # 热应用
        assert ui.config.audio.onset_rms == 2500
        saved = json.loads((tmp_path / 'config.json').read_text(encoding='utf-8'))
        assert saved['audio']['onset_rms'] == 2500   # 持久化
        # 监控 API 立即反映新门限
        r2 = _post_json(ui, '/api/mic_gate', {'value': 99999})
        assert r2['value'] == 20000             # 上界钳制
        r3 = _post_json(ui, '/api/mic_gate', {'value': 1})
        assert r3['value'] == 100               # 下界钳制

    def test_mic_gate_invalid_value(self, ui):
        req = urllib.request.Request(
            'http://127.0.0.1:%d/api/mic_gate' % ui.port,
            data=json.dumps({'value': 'abc'}).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=5)
        assert ei.value.code == 400

    def test_barge_gate_hot_apply_and_persist(self, ui, tmp_path):
        """打断门限：写配置 + 热改 config 对象（barge 线程每帧读）+ 钳制。"""
        r = _post_json(ui, '/api/barge_gate', {'value': 2200})
        assert r == {'ok': True, 'value': 2200}
        assert ui.config.wake.barge_min_rms == 2200      # 热应用
        saved = json.loads((tmp_path / 'config.json').read_text(encoding='utf-8'))
        assert saved['wake']['barge_min_rms'] == 2200    # 持久化
        assert _post_json(ui, '/api/barge_gate', {'value': -5})['value'] == 0
        assert _post_json(ui, '/api/barge_gate', {'value': 99999})['value'] == 32767

    def test_prompt_prefix_syncs_voice_agent(self, ui, tmp_path):
        """设置页改系统提示词 → 同步写进 voice agent 文件（保留 frontmatter）。"""
        agent_file = tmp_path / 'voice.md'
        agent_file.write_text(
            '---\ndescription: 语音\nmode: primary\n---\n\n旧提示词\n',
            encoding='utf-8')
        ui.VOICE_AGENT_PATH = str(agent_file)
        _post_json(ui, '/api/config', {'patch': {
            'llm': {'prompt_prefix': '新提示词：语音回复规则'}}})
        content = agent_file.read_text(encoding='utf-8')
        assert content.startswith('---\n')          # frontmatter 保留
        assert '新提示词：语音回复规则' in content
        assert '旧提示词' not in content
        # 持久化到配置文件
        data = _get_json(ui, '/api/config')
        assert data['llm']['prompt_prefix'] == '新提示词：语音回复规则'

    def test_prompt_prefix_sync_missing_agent_file(self, ui, tmp_path):
        """agent 文件不存在时同步是 no-op，不崩溃也不创建文件。"""
        missing = tmp_path / 'no-such-agent.md'
        ui.VOICE_AGENT_PATH = str(missing)
        r = _post_json(ui, '/api/config', {'patch': {
            'llm': {'prompt_prefix': '随便什么'}}})
        assert r['ok']
        assert not missing.exists()

    def test_voice_prefix_configurable_and_hot_applied(self, ui):
        """消息前缀可配置：持久化 + 热改运行中 LLM 客户端。"""
        client = SimpleNamespace(voice_prefix='【语音消息】')
        ui.llm = client
        r = _post_json(ui, '/api/config', {'patch': {
            'llm': {'voice_prefix': '[语音]'}}})
        assert r['ok']
        assert client.voice_prefix == '[语音]'      # 热应用到运行中客户端
        assert ui.config.llm.voice_prefix == '[语音]'
        data = _get_json(ui, '/api/config')
        assert data['llm']['voice_prefix'] == '[语音]'
        # 默认值接口也带该字段
        defaults = _get_json(ui, '/api/config/defaults')
        assert defaults['llm']['voice_prefix'] == '【语音消息】'

    def test_transcript(self, ui):
        ui.state.record_turn('测试问题', '测试回答',
                             timings={'total_ms': 100})
        data = _get_json(ui, '/api/transcript')
        assert data[-1]['user'] == '测试问题'
        assert data[-1]['assistant'] == '测试回答'

    def test_clear_history(self, ui):
        ui.state.record_turn('x', 'y')
        assert _post_json(ui, '/api/history/clear', {})['ok']
        assert _get_json(ui, '/api/transcript') == []

    def test_agent_state_select_and_new(self, ui):
        class FakeLLM:
            session = 'ses_old'
            agent = 'build'
            switched = None

            def list_agents(self, directory=''):
                return [{'id': 'build', 'name': 'Build', 'mode': 'primary',
                         'description': 'default'},
                        {'id': 'plan', 'name': 'Plan', 'mode': 'primary'},
                        {'id': 'title', 'name': 'Title', 'mode': 'primary',
                         'hidden': True}]

            def list_sessions(self, limit=30, directory=''):
                return [{'id': 'ses_old', 'title': '旧会话', 'agent': 'build',
                         'model': {'id': 'm1'}, 'time': {'updated': 1}},
                        {'id': 'ses_new', 'title': '新会话', 'agent': 'build',
                         'model': {'id': 'm2'}, 'time': {'updated': 2}}]

            def switch_agent(self, session, agent):
                self.switched = (session, agent)
                return True

            def create_session(self, agent='', title='', directory=''):
                return {'id': 'ses_created', 'title': title or '新会话',
                        'agent': agent}

        fake = FakeLLM()
        ui.llm = fake
        data = _get_json(ui, '/api/agent/state')
        assert data['ok']
        assert [a['id'] for a in data['agents']] == ['build', 'plan', 'title']
        assert data['current']['session'] == 'ses_old'

        r = _post_json(ui, '/api/agent/select', {
            'session': 'ses_new', 'agent': 'plan', 'apply_agent': True})
        assert r['ok'] and r['applied']
        assert fake.switched == ('ses_new', 'plan')
        assert ui.config.llm.session == 'ses_new'
        assert ui.config.llm.agent == 'plan'

        r = _post_json(ui, '/api/agent/new',
                       {'agent': 'plan', 'title': '语音测试'})
        assert r['ok'] and r['session']['id'] == 'ses_created'
        assert ui.config.llm.session == 'ses_created'

    def test_agent_state_project_switch(self, ui, monkeypatch, tmp_path):
        """切换项目后，会话/Agent 列表跟随所选项目；新建会话也落在该项目。"""
        other = tmp_path / 'proj-b'
        other.mkdir()
        monkeypatch.chdir(other)
        seen = {}

        class FakeLLM:
            session = 'ses_b'
            agent = 'build'

            def list_agents(self, directory=''):
                seen['agents_dir'] = directory
                return [{'id': 'build', 'name': 'Build', 'mode': 'primary'}]

            def list_sessions(self, limit=30, directory=''):
                seen['sessions_dir'] = directory
                return [{'id': 'ses_b', 'title': 'B 项目会话',
                         'agent': 'build',
                         'location': {'directory': str(other)}}]

            def list_projects(self):
                return [{'id': 'p1', 'directory': '/home/wd/other-a'},
                        {'id': 'p2', 'directory': str(other)}]

            def create_session(self, agent='', title='', directory=''):
                seen['created_dir'] = directory
                return {'id': 'ses_c', 'agent': agent}

        ui.llm = FakeLLM()
        data = _get_json(ui, '/api/agent/state?directory=%s'
                         % urllib.parse.quote(str(other), safe=''))
        assert data['ok']
        assert data['directory'] == str(other)
        assert seen['agents_dir'] == str(other)
        assert seen['sessions_dir'] == str(other)
        dirs = [p['directory'] for p in data['projects']]
        assert str(other) in dirs           # 所选项目在列表里
        assert '/home/wd/other-a' in dirs
        assert data['sessions'][0]['directory'] == str(other)
        assert data['current']['directory'] == str(other)

        # 当前目录不在项目列表里时自动补上，并排在最前
        monkeypatch.chdir(tmp_path)
        data = _get_json(ui, '/api/agent/state')
        assert data['projects'][0]['directory'] == str(tmp_path)

        r = _post_json(ui, '/api/agent/new',
                       {'agent': 'build', 'title': 'x',
                        'directory': str(other)})
        assert r['ok'] and seen['created_dir'] == str(other)

    def test_agent_state_shows_cross_project_binding(self, ui):
        """绑定的会话属于其他项目时，也能展示其信息。"""
        class FakeLLM:
            session = 'ses_remote'
            agent = ''

            def list_agents(self, directory=''):
                return []

            def list_sessions(self, limit=30, directory=''):
                return []   # 当前项目里没有这个会话

            def get_session(self, sid):
                return {'id': sid, 'title': '远程会话', 'agent': 'plan',
                        'model': {'id': 'm9'},
                        'time': {'updated': 3},
                        'location': {'directory': '/home/wd/remote'}}

        ui.llm = FakeLLM()
        data = _get_json(ui, '/api/agent/state')
        assert data['ok']
        cur = data['current']
        assert cur['session'] == 'ses_remote'
        assert cur['agent'] == 'plan'          # 从远程会话信息里补出 agent
        assert cur['directory'] == '/home/wd/remote'
        assert cur['session_info']['title'] == '远程会话'

    def test_voice_text_roundtrip(self, ui, tmp_path, monkeypatch):
        ui._voices_file = str(tmp_path / 'voices.json')
        ui._custom_voices = {}
        ui._voice_texts = {}
        ui._default_voice = ''
        ref = tmp_path / 'ref.wav'
        ref.write_bytes(b'fake')
        monkeypatch.setattr('shutil.copyfile', lambda *a: None)
        ui.add_custom_voice('测试音', str(ref), '这是参考文字')
        data = _get_json(ui, '/api/tts/spks')
        assert data['texts']['测试音'] == '这是参考文字'
        monkeypatch.setattr(ui, '_regen_wake_replies', lambda *a: None)
        ui.set_default_voice('测试音')
        assert os.environ.get('VAS_TTS_PROMPT_TEXT') == '这是参考文字'
        saved = json.loads((tmp_path / 'voices.json').read_text(encoding='utf-8'))
        assert saved['texts']['测试音'] == '这是参考文字'
        os.environ.pop('VAS_TTS_PROMPT_WAV', None)
        os.environ.pop('VAS_TTS_PROMPT_TEXT', None)
        os.environ.pop('VOICE_COSYVOICE_PROMPT', None)

    def test_page_contains_tabs(self, ui):
        status, body, ctype = _get(ui, '/')
        assert status == 200
        assert 'text/html' in ctype
        text = body.decode('utf-8')
        assert '控制台' in text and '音色' in text and '系统' in text
        # 「对话」tab 已删除（延迟/对话明细由监控页承接，系统事件挪到系统页）
        assert 'data-tab="chat"' not in text
        assert 'id="tab-chat"' not in text
        assert 'id="events"' in text          # 系统事件卡仍在（系统 tab）
