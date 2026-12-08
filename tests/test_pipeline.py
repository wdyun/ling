# -*- coding: utf-8 -*-
"""StreamingSpeaker 多轮播报 + 播报内容过滤回归测试。

历史 bug：worker 线程在每轮 finish() 的 None 哨兵处 break 退出，
导致只有第一轮有声音，后续轮次的音频被静默丢弃、队列塞满后主线程卡死。

新增：LLM 泄漏的英文思考过程不得进入 TTS（strip_non_chinese + _enqueue 过滤）。
"""
import os
import time

import pytest


class FakeSynth:
    """假合成器：记录收到的文本，每段出一小块静音 PCM。"""
    name = 'fake'
    supports_stream = True

    def __init__(self):
        self.seen: list[str] = []

    def synthesize(self, text):
        self.seen.append(text)
        from vas.tts import AudioClip
        return AudioClip(pcm=b'\x00\x00' * 240, sample_rate=24000)

    def stream(self, text):
        clip = self.synthesize(text)
        if clip is not None:
            yield clip


class TestStreamingSpeaker:
    """多轮 push/finish/wait 循环。"""

    def test_multi_turn_playback(self):
        from vas.pipeline import StreamingSpeaker

        sp = StreamingSpeaker(FakeSynth(), player_cmd='/bin/true')
        played = []
        # 拦截真实播放进程，只记录收到的音频块
        sp._play = lambda clip: (played.append(clip), None)[1]

        for turn in range(3):
            sp.push('第一句。第二句。')
            sp.finish()
            assert sp.wait(timeout=5), '第 %d 轮播放超时' % turn

        # 旧 bug 下只有第 1 轮会被播放（线程已死）；现在每轮至少一块
        assert len(played) >= 3, '播放块数=%d，每轮都应有声音' % len(played)

    def test_finish_without_push(self):
        from vas.pipeline import StreamingSpeaker

        sp = StreamingSpeaker(FakeSynth(), player_cmd='/bin/true')
        sp.finish()
        assert sp.wait(timeout=5)

    def test_finish_after_stop_does_not_hang(self):
        """回归：stop() 之后再 finish() 不能清掉 _done，否则 wait 会卡满超时。"""
        from vas.pipeline import StreamingSpeaker

        sp = StreamingSpeaker(FakeSynth(), player_cmd='/bin/true')
        sp._play = lambda clip: None
        sp.push('一句。')
        sp.stop()
        start = time.time()
        sp.finish()
        sp.wait(timeout=1.0)
        assert time.time() - start < 0.5

    def test_stop_then_reset_reusable(self):
        from vas.pipeline import StreamingSpeaker

        sp = StreamingSpeaker(FakeSynth(), player_cmd='/bin/true')
        played = []
        sp._play = lambda clip: (played.append(clip), None)[1]

        sp.push('你好。')
        sp.stop()
        sp.reset()
        sp.push('再见。')
        sp.finish()
        assert sp.wait(timeout=5)
        assert len(played) >= 1


class TestSpeechFilter:
    """英文旁白过滤：只有干净的中文内容进 TTS。"""

    def test_strip_english_lines(self):
        from vas.segment import strip_non_chinese
        text = ('The user is asking me to recite a poem.\n'
                '好的，我来背诵一首唐诗。\n'
                'Let me think about which poem to choose.\n'
                '春眠不觉晓，处处闻啼鸟。')
        out = strip_non_chinese(text)
        assert 'The user' not in out
        assert 'Let me think' not in out
        assert '好的，我来背诵一首唐诗。' in out
        assert '春眠不觉晓' in out

    def test_mixed_chinese_kept(self):
        from vas.segment import strip_non_chinese
        line = '用 Python 写脚本很简单。'
        assert strip_non_chinese(line).strip() == line

    def test_mixed_line_drops_long_english(self):
        from vas.segment import strip_non_chinese
        out = strip_non_chinese('I should pick a famous one. 好的。')
        assert 'I should' not in out
        assert '好的。' in out

    def test_speaker_never_synthesizes_english(self):
        from vas.pipeline import StreamingSpeaker
        synth = FakeSynth()
        sp = StreamingSpeaker(synth, player_cmd='/bin/true')
        sp._play = lambda clip: None
        # 英文思考过程（带换行，按行切段）与中文正文混着进来
        sp.push('The user is asking me to recite a poem.\n')
        sp.push('I should pick a famous one. ')
        sp.push('好的，我来背诵。')
        sp.finish()
        assert sp.wait(timeout=5)
        joined = ''.join(synth.seen)
        assert 'The user' not in joined
        assert 'I should' not in joined
        assert '好的，我来背诵' in joined


class TestBargeKeywords:
    """打断词必须都能被 KWS 模型词表编码（否则播报中打不断）。"""

    def test_all_barge_words_encodable(self):
        model_dir = os.path.expanduser(
            '~/models/sherpa-kws/'
            'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01')
        if not os.path.isdir(model_dir):
            pytest.skip('KWS 模型不存在')
        from vas.config import WakeConfig
        from vas.wake import SherpaKWS
        words = WakeConfig().barge_words
        k = SherpaKWS(model_dir, words)
        k.set_custom_keywords(words)
        path = k._write_keywords()
        with open(path, encoding='utf-8') as f:
            content = f.read()
        for w in words:
            assert ('@%s' % w) in content, '打断词"%s"无法编码进关键词文件' % w
        os.unlink(path)
        os.rmdir(os.path.dirname(path))
