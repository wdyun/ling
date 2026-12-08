# -*- coding: utf-8 -*-
"""核心模块导入与基础功能测试。"""
import pytest


class TestImports:
    """测试所有模块能正常导入。"""

    def test_config(self):
        from vas.config import Config
        cfg = Config.load()
        assert cfg.tts is not None
        assert cfg.asr is not None

    def test_tts_base(self):
        from vas.tts import Synthesizer, AudioClip, FallbackSynthesizer
        assert Synthesizer is not None
        assert AudioClip is not None

    def test_asr_base(self):
        from vas.asr import Transcriber, FallbackTranscriber
        assert Transcriber is not None

    def test_audio(self):
        from vas.audio import MicrophoneStream, AudioPlayer, VAD
        assert MicrophoneStream is not None
        assert AudioPlayer is not None

    def test_wake(self):
        from vas.wake import WakeDetector, WakeMatcher, SherpaKWS
        assert WakeDetector is not None
        assert WakeMatcher is not None

    def test_llm(self):
        from vas.llm import ChatClient, OpenCodeCLI, EchoClient
        assert ChatClient is not None
        assert EchoClient is not None

    def test_segment(self):
        from vas.segment import clean_for_speech, split_sentences, SegConfig
        assert clean_for_speech is not None
        assert split_sentences is not None


class TestAudioClip:
    """测试 AudioClip 数据类。"""

    def test_duration(self):
        from vas.tts import AudioClip
        clip = AudioClip(pcm=b'\x00' * 48000, sample_rate=24000, channels=1, sample_width=2)
        assert abs(clip.duration - 1.0) < 0.01  # 1秒音频

    def test_empty(self):
        from vas.tts import AudioClip
        clip = AudioClip()
        assert clip.duration == 0.0


class TestSegment:
    """测试文本切分。"""

    def test_short_text_no_split(self):
        from vas.segment import split_sentences, SegConfig
        text = '你好，今天天气不错。'
        segs = split_sentences(text, SegConfig(first_max=30))
        assert len(segs) == 1
        assert segs[0] == text

    def test_long_text_split(self):
        from vas.segment import split_sentences, SegConfig
        text = '这是一个很长的句子。' * 20
        segs = split_sentences(text, SegConfig(seg_chars=35, first_max=30))
        assert len(segs) > 1
        assert all(len(s) <= 35 for s in segs)

    def test_clean_for_speech(self):
        from vas.segment import clean_for_speech
        text = '**加粗** 和 `代码` 和 [链接](http://example.com)'
        clean = clean_for_speech(text)
        assert '**' not in clean
        assert '`' not in clean
        assert '链接' in clean


class TestWakeMatcher:
    """测试唤醒词匹配。"""

    def test_exact_match(self):
        from vas.wake import WakeMatcher
        m = WakeMatcher(['贾维斯', '小迪'])
        assert m.match('贾维斯你好')
        assert m.match('小迪在吗')

    def test_no_match(self):
        from vas.wake import WakeMatcher
        m = WakeMatcher(['贾维斯'])
        assert not m.match('今天天气不错')

    def test_strip_wake(self):
        from vas.wake import WakeMatcher
        m = WakeMatcher(['小迪'])
        rest = m.strip_wake('小迪今天天气')
        assert rest == '今天天气'


class TestEchoClient:
    """测试 EchoClient（LLM 回显）。"""

    def test_send_and_reply(self):
        from vas.llm import EchoClient
        client = EchoClient()
        client.send('你好')
        chunks = list(client.wait_reply(0))
        assert len(chunks) == 2
        assert chunks[0].kind == 'ack'
        assert chunks[1].kind == 'final'
        assert '你好' in chunks[1].text