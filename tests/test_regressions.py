# -*- coding: utf-8 -*-
"""针对实际运行中暴露的问题的回归测试。

重点覆盖：
  1) 唤醒/播报后不要把助手自己的声音录成用户提问（UtteranceBuffer / mic.drain）
  2) 回复开头的预录快速应答要真的播放，并去掉重复文本
  3) 播报产生的临时 WAV 文件要清理
  4) nothink 切换成功但 API 返回空对象时不能误判为失败
"""
import os

import pytest


class TestUtteranceBuffer:
    def test_silence_alone_never_finishes(self):
        from vas.audio.vad import UtteranceBuffer

        buf = UtteranceBuffer(silence_sec=0.12, frame_ms=30, max_frames=1000)
        frame = b'\x00\x00' * 480
        for _ in range(20):  # 600ms 纯静音
            assert not buf.add(frame, False)
        # 静音被丢弃，不应把空音频送去 ASR
        assert buf.get_utterance() == b''

    def test_speech_then_silence_finishes(self):
        from vas.audio.vad import UtteranceBuffer

        buf = UtteranceBuffer(silence_sec=0.12, frame_ms=30, max_frames=1000,
                              onset_frames=3)
        frame = b'\x00\x00' * 480
        assert not buf.add(frame, True)   # 起音
        assert not buf.add(frame, True)
        assert not buf.add(frame, True)   # 达到 onset
        for i in range(4):                # 3 帧静音 = 90ms... 到第 4 帧满足 120ms
            done = buf.add(frame, False)
            if done:
                break
        assert done
        assert len(buf.get_utterance()) > 0

    def test_no_speech_at_max_frames_does_not_finish(self):
        from vas.audio.vad import UtteranceBuffer

        buf = UtteranceBuffer(silence_sec=10, frame_ms=30, max_frames=5)
        frame = b'\x00\x00' * 480
        for _ in range(10):
            assert not buf.add(frame, False)
        assert buf.get_utterance() == b''


class FakeSynth:
    name = 'fake'
    supports_stream = True

    def synthesize(self, text):
        from vas.tts import AudioClip
        return AudioClip(pcm=b'\x00\x00' * 240, sample_rate=24000)

    def stream(self, text):
        clip = self.synthesize(text)
        if clip is not None:
            yield clip


class TestQuickReply:
    def test_play_quick_ack_strips_prefix(self):
        from vas.pipeline import StreamingSpeaker

        sp = StreamingSpeaker(FakeSynth(), player_cmd='/bin/true')
        played = []
        sp.play_quick_reply = lambda text, tick=None: (played.append(text), True)[1]

        # "好的"已按需求移除（避免与正文音色不一致），用仍存在的确认语测
        rest = sp.play_quick_ack('明白，我来查一下天气。')
        assert played == ['明白']
        assert rest == '我来查一下天气。'

    def test_wake_replies_are_random_pool(self):
        """唤醒应答应有多个预录文件，play_wake_reply 随机播其一。"""
        import vas.pipeline as pl

        sp = pl.StreamingSpeaker(FakeSynth(), player_cmd='/bin/true')
        assert len(sp._wake_replies) >= 2, '唤醒应答文件太少，无法随机'

        seen = []

        class FakeProc:
            returncode = 0

            def __init__(self, cmd, **kw):
                seen.append(cmd[1])

            def poll(self):
                return 0

            def terminate(self):
                pass

        orig = pl.subprocess.Popen
        pl.subprocess.Popen = FakeProc
        try:
            for _ in range(30):
                assert sp.play_wake_reply()
        finally:
            pl.subprocess.Popen = orig
        assert len(set(seen)) >= 2, '唤醒应答没有随机切换文件'

    def test_classify_quick_prefix_waits_for_partial(self):
        from vas.pipeline import StreamingSpeaker

        sp = StreamingSpeaker(FakeSynth(), player_cmd='/bin/true')
        sp._quick_replies = {'好的': 'x', '知道了': 'y'}
        assert sp.classify_quick_prefix('好') == (False, None)
        assert sp.classify_quick_prefix('知道') == (False, None)
        assert sp.classify_quick_prefix('好的，我') == (True, '好的')
        assert sp.classify_quick_prefix('今天天气') == (True, None)

    def test_play_quick_ack_keeps_text_when_no_match(self):
        from vas.pipeline import StreamingSpeaker

        sp = StreamingSpeaker(FakeSynth(), player_cmd='/bin/true')
        played = []
        sp.play_quick_reply = lambda text: (played.append(text), True)[1]

        rest = sp.play_quick_ack('今天天气不错。')
        assert played == []
        assert rest == '今天天气不错。'

    def test_pcm_clip_temp_file_is_cleaned_up(self):
        from vas.pipeline import StreamingSpeaker
        from vas.tts import AudioClip

        sp = StreamingSpeaker(FakeSynth(), player_cmd='/bin/true')
        clip = AudioClip(pcm=b'\x00\x00' * 240, sample_rate=24000)
        proc = sp._play(clip)
        try:
            assert clip.path and os.path.isfile(clip.path)
        finally:
            if proc is not None:
                proc.wait(timeout=5)
        clip.cleanup()
        assert not os.path.exists(clip.path)


class TestStripAck:
    def test_strip_wake_ack_variants(self):
        from vas.wake import WakeMatcher

        m = WakeMatcher(['贾维斯', '小迪'])
        for raw in ('唉，在的背诵一下唐诗', '哎在的，背诵一下唐诗',
                    '诶，在的。背诵一下唐诗', '爱在的，背诵一下唐诗',
                    '在的，背诵一下唐诗'):
            assert m.strip_ack(raw) == '背诵一下唐诗'

    def test_strip_randomized_wake_replies(self):
        """随机唤醒应答池里的每一种被误录进提问时都要能剥掉。"""
        from vas.wake import WakeMatcher

        m = WakeMatcher(['贾维斯'])
        for raw in ('在呢，背诵一下唐诗', '来了背诵一下唐诗',
                    '嗯哼，背诵一下唐诗', '诶，你好，背诵一下唐诗',
                    '在的在的背诵一下唐诗', '听到啦，背诵一下唐诗'):
            assert m.strip_ack(raw) == '背诵一下唐诗', '未剥掉: %s' % raw

    def test_plain_question_untouched(self):
        from vas.wake import WakeMatcher

        m = WakeMatcher(['贾维斯'])
        assert m.strip_ack('背诵一下唐诗') == '背诵一下唐诗'
        # "在吗"是正常提问，不能被当成应答剥掉
        assert m.strip_ack('在吗？') == '在吗？'


class TestMicDrain:
    def test_drain_discards_buffered_audio(self):
        from vas.audio.recorder import MicrophoneStream

        r, w = os.pipe()
        f = os.fdopen(r, 'rb')
        try:
            mic = MicrophoneStream.__new__(MicrophoneStream)
            mic._stream = f
            mic._running = True
            mic._proc = None
            mic.frame_bytes = 100
            mic._buf = bytearray()
            mic._stall_timeout = 2.0
            os.write(w, b'x' * 1000)
            assert mic.drain() == 1000
            os.write(w, b'y' * 300)
            gen = mic.frames()
            assert len(next(gen)) == 100
            mic._running = False
            gen.close()
        finally:
            f.close()
            os.close(w)


class TestMicStall:
    """断流自愈：长时间无数据或 EOF 应自动重启采集，绝不永久阻塞。

    回归背景：打断强杀播放进程后 USB 声卡采集冻结，arecord 假活不写管道，
    旧实现在管道读上永久阻塞，整个助手僵死。
    """

    def _make_mic(self):
        from vas.audio.recorder import MicrophoneStream

        r, w = os.pipe()
        f = os.fdopen(r, 'rb')
        mic = MicrophoneStream.__new__(MicrophoneStream)
        mic._stream = f
        mic._running = True
        mic._proc = None
        mic.frame_bytes = 100
        mic._buf = bytearray()
        mic._stall_timeout = 0.2   # 测试用短超时
        mic._restarts = 0
        return mic, f, w

    def test_no_data_triggers_restart_and_returns_none(self):
        mic, f, w = self._make_mic()
        calls = []
        mic._restart = lambda: calls.append(1)
        try:
            assert mic.read_frame() is None
            assert calls == [1]
        finally:
            f.close()
            os.close(w)

    def test_eof_triggers_restart(self):
        mic, f, w = self._make_mic()
        calls = []
        mic._restart = lambda: calls.append(1)
        os.close(w)   # 写端关闭 → EOF
        try:
            assert mic.read_frame() is None
            assert calls == [1]
        finally:
            f.close()

    def test_recovers_after_restart(self):
        mic, f, w = self._make_mic()
        mic._restart = lambda: None
        try:
            assert mic.read_frame() is None          # 先断流一次
            os.write(w, b'q' * 100)
            assert mic.read_frame() == b'q' * 100    # 恢复后正常出帧
        finally:
            f.close()
            os.close(w)

    def test_frames_generator_survives_stall(self):
        import threading
        import time as _time

        mic, f, w = self._make_mic()
        restarted = []
        mic._restart = lambda: restarted.append(1)
        try:
            def writer():
                _time.sleep(0.3)
                os.write(w, b'g' * 100)

            t = threading.Thread(target=writer, daemon=True)
            t.start()
            gen = mic.frames()
            # 初始无数据：0.2s 断流检测触发重启后生成器不死，继续等；
            # writer 写入数据后应正常出帧
            assert len(next(gen)) == 100
            assert restarted, '应至少经历一次断流重启'
            mic._running = False
            gen.close()
        finally:
            f.close()
            os.close(w)


class TestNothink:
    def test_empty_api_response_is_still_success(self):
        from vas.llm.opencode import OpenCodeCLI

        client = OpenCodeCLI(cli_bin='/bin/true', nothink=True)
        client.session = 'ses_test'

        calls = []

        def fake_api(verb, path, data=None):
            calls.append((verb, path, data))
            if verb == 'get':
                return {'model': {'id': 'm', 'providerID': 'p', 'variant': 'default'}}
            if path.endswith('/model'):
                return {}   # 成功但没有输出
            return {}

        client._api = fake_api
        client.switch_nothink()
        # API 返回 {} 也要保留原模型，回复后才能恢复
        assert client._orig_model is not None
        assert client._orig_model['id'] == 'm'

    def test_error_message_raises_reply_error(self):
        from vas.llm.opencode import OpenCodeCLI, ReplyError

        client = OpenCodeCLI(cli_bin='/bin/true')
        client.session = 'ses_test'
        client._api = lambda *a, **k: [{
            'info': {
                'type': 'assistant',
                'time': {'created': 10},
                'error': {'message': 'model overloaded'},
            },
        }]
        with pytest.raises(ReplyError):
            client._fetch_reply(0)


class TestThinkVariant:
    def test_nothink_then_restore_to_thinking_even_if_stuck(self):
        from vas.llm.opencode import OpenCodeCLI

        client = OpenCodeCLI(cli_bin='/bin/true', nothink=True,
                             think_variant='default')
        client.session = 'ses_test'
        posts = []

        def fake_api(verb, path, data=None):
            if verb == 'get':
                # 会话被历史 bug 卡在 nothink
                return {'model': {'id': 'm', 'providerID': 'p',
                                   'variant': 'nothink'}}
            if verb == 'post':
                posts.append(data)
                return {}
            return {}

        client._api = fake_api
        client.switch_nothink()
        assert client._orig_model['variant'] == 'default'
        assert posts[-1]['model']['variant'] == 'nothink'

        client.restore_model()
        assert posts[-1]['model']['variant'] == 'default'
        assert client._orig_model is None

    def test_skip_switch_when_model_has_no_nothink_variant(self):
        from vas.llm.opencode import OpenCodeCLI

        client = OpenCodeCLI(cli_bin='/bin/true', nothink=True)
        client.session = 'ses_test'
        posts = []

        def fake_api(verb, path, data=None):
            if verb == 'get' and path == '/api/session/ses_test':
                return {'model': {'id': 'deepseek-flash',
                                  'providerID': 'deepseek',
                                  'variant': 'default'}}
            if verb == 'get' and path == '/api/model':
                return [{'id': 'deepseek-flash', 'providerID': 'deepseek',
                         'variants': [{'id': 'low'}, {'id': 'high'}]}]
            if verb == 'post':
                posts.append((path, data))
                return {}
            return {}

        client._api = fake_api
        client.switch_nothink()
        # 没有 nothink 变体时绝不能硬切，否则下一轮直接报错
        assert posts == []
        assert client._orig_model is None

    def test_ensure_thinking_corrects_stuck_session(self):
        from vas.llm.opencode import OpenCodeCLI

        client = OpenCodeCLI(cli_bin='/bin/true', think_variant='default')
        client.session = 'ses_test'
        posts = []

        def fake_api(verb, path, data=None):
            if verb == 'get':
                return {'model': {'id': 'm', 'providerID': 'p',
                                  'variant': 'nothink'}}
            if verb == 'post':
                posts.append(data)
                return {}
            return {}

        client._api = fake_api
        client.ensure_thinking()
        assert posts[-1]['model']['variant'] == 'default'


class TestSessionResolve:
    def test_prefers_voice_session_over_desktop_session(self, tmp_path,
                                                       monkeypatch):
        from vas.llm import opencode

        monkeypatch.setattr(opencode, '_SESSION_STATE', str(tmp_path / 'sid'))
        monkeypatch.chdir(tmp_path)
        client = opencode.OpenCodeCLI(cli_bin='/bin/true')
        # 故意把桌面会话排在最新，语音会话排第二
        client._api = lambda verb, path, data=None: [
            {'id': 'ses_desktop', 'title': '排查并修复问题'},
            {'id': 'ses_voice', 'title': '语音会话 2026-12-06 12:01'},
        ] if path.startswith('/api/session?') else {}
        client.resolve_session()
        assert client.session == 'ses_voice'
        assert (tmp_path / 'sid').read_text().strip() == 'ses_voice'

    def test_reuses_remembered_session(self, tmp_path, monkeypatch):
        from vas.llm import opencode

        state = tmp_path / 'sid'
        state.write_text('ses_remembered')
        monkeypatch.setattr(opencode, '_SESSION_STATE', str(state))
        monkeypatch.chdir(tmp_path)
        client = opencode.OpenCodeCLI(cli_bin='/bin/true')

        def fake_api(verb, path, data=None):
            if path == '/api/session/ses_remembered':
                return {'id': 'ses_remembered',
                        'location': {'directory': str(tmp_path)}}
            raise AssertionError('不该再列出/新建会话: %s' % path)

        client._api = fake_api
        client.resolve_session()
        assert client.session == 'ses_remembered'

    def test_creates_voice_session_when_none_exists(self, tmp_path,
                                                    monkeypatch):
        from vas.llm import opencode

        monkeypatch.setattr(opencode, '_SESSION_STATE', str(tmp_path / 'sid'))
        monkeypatch.chdir(tmp_path)
        client = opencode.OpenCodeCLI(cli_bin='/bin/true')
        created = {}

        def fake_api(verb, path, data=None):
            if path.startswith('/api/session?'):
                return [{'id': 'ses_desktop', 'title': '排查并修复问题'}]
            if verb == 'post' and path == '/api/session':
                created.update(data)
                return {'id': 'ses_new'}
            return {}

        client._api = fake_api
        client.resolve_session()
        assert client.session == 'ses_new'
        assert created['title'].startswith('语音会话')
        assert (tmp_path / 'sid').read_text().strip() == 'ses_new'

    def test_bound_session_from_other_project_is_kept(self, tmp_path,
                                                      monkeypatch):
        """显式绑定的会话可以属于其他项目：只要存在就直接使用。"""
        from vas.llm import opencode

        monkeypatch.chdir(tmp_path)
        client = opencode.OpenCodeCLI(cli_bin='/bin/true',
                                      session='ses_bound')

        def fake_api(verb, path, data=None):
            if path == '/api/session/ses_bound':
                return {'id': 'ses_bound',
                        'location': {'directory': '/some/other/project'}}
            raise AssertionError('绑定的会话不应再走自动解析: %s' % path)

        client._api = fake_api
        client.resolve_session()
        assert client.session == 'ses_bound'
        assert client._prompt_sent is False

    def test_list_projects_dedups(self):
        from vas.llm.opencode import OpenCodeCLI

        client = OpenCodeCLI(cli_bin='/bin/true')
        client._api = lambda verb, path, data=None: [
            {'id': 'p1', 'canonical': '/home/wd/a'},
            {'id': 'p2', 'canonical': '/home/wd/b'},
            {'id': 'p3', 'canonical': '/home/wd/a'},
            {'id': 'p4'},
        ]
        assert client.list_projects() == [
            {'id': 'p1', 'directory': '/home/wd/a'},
            {'id': 'p2', 'directory': '/home/wd/b'},
        ]

    def test_get_session(self):
        from vas.llm.opencode import OpenCodeCLI

        client = OpenCodeCLI(cli_bin='/bin/true')

        def fake_api(verb, path, data=None):
            if path == '/api/session/ses_x':
                return {'id': 'ses_x', 'title': 'x'}
            return {}

        client._api = fake_api
        assert client.get_session('ses_x')['id'] == 'ses_x'
        assert client.get_session('ses_missing') is None
        assert client.get_session('') is None


class TestVoiceMarker:
    """【语音消息】标记每条必带；详细说明只在首条携带。"""

    def test_marker_on_every_message(self):
        from vas.llm import opencode

        client = opencode.OpenCodeCLI(cli_bin='/bin/true',
                                      session='ses_x',
                                      prompt_prefix='请简短回答。')
        sent = []

        def fake_api(verb, path, data=None):
            sent.append(data['text'])
            return {}

        client._api = fake_api
        client.send('第一条')
        client.send('第二条')
        assert sent == ['【语音消息】请简短回答。第一条',
                        '【语音消息】第二条']

    def test_mcp_mode_default_has_no_extra_prefix(self):
        from vas.config import LLMConfig
        from vas.llm import opencode

        # 朗读走 MCP tts_speak 后，前缀规则在全局 instructions 里，
        # 默认不再附加任何前缀
        assert LLMConfig.prompt_prefix == ''
        client = opencode.OpenCodeCLI(cli_bin='/bin/true', session='ses_x')
        sent = []

        def fake_api(verb, path, data=None):
            sent.append(data['text'])
            return {}

        client._api = fake_api
        client.send('测试')
        client.send('再来一条')
        assert sent == ['【语音消息】测试', '【语音消息】再来一条']

    def test_custom_voice_prefix(self):
        from vas.llm import opencode

        # 自定义前缀生效；空串=不带前缀
        client = opencode.OpenCodeCLI(cli_bin='/bin/true', session='ses_x',
                                      voice_prefix='[语音]')
        sent = []

        def fake_api(verb, path, data=None):
            sent.append(data['text'])
            return {}

        client._api = fake_api
        client.send('你好')
        assert sent == ['[语音]你好']

        client.voice_prefix = ''
        client.send('你好')
        assert sent[-1] == '你好'

    def test_retry_after_failure_regains_detail(self):
        from vas.llm import opencode

        client = opencode.OpenCodeCLI(cli_bin='/bin/true',
                                      session='ses_x',
                                      prompt_prefix='详细说明')
        sent = []
        state = {'fail': True}

        def fake_api(verb, path, data=None):
            sent.append(data['text'])
            return None if state['fail'] else {}

        client._api = fake_api
        try:
            client.send('第一条')
        except RuntimeError:
            pass
        assert client._prompt_sent is False
        state['fail'] = False
        client.send('重试')
        assert sent == ['【语音消息】详细说明第一条',
                        '【语音消息】详细说明重试']
