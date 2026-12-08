# -*- coding: utf-8 -*-
"""异步播报管道测试：合成/播放与文本生产解耦。"""
import threading
import time

from vas.tts import AudioClip


class FakeProc:
    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        pass


class SlowSynth:
    """每段合成慢一点，用于验证 push 不会被合成阻塞。"""

    name = 'slow'
    supports_stream = True

    def __init__(self, delay: float = 0.25):
        self.delay = delay
        self.started: list[str] = []
        self.lock = threading.Lock()

    def synthesize(self, text):
        return AudioClip(pcm=b'\x00\x00' * 240, sample_rate=24000)

    def stream(self, text):
        with self.lock:
            self.started.append(text)
        time.sleep(self.delay)
        yield self.synthesize(text)


class BlockingSynth:
    """第一段卡住，直到 release；用于验证 stop/reset 丢弃旧轮。"""

    name = 'blocking'
    supports_stream = True

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def synthesize(self, text):
        return AudioClip(pcm=b'\x00\x00' * 240, sample_rate=24000)

    def stream(self, text):
        self.entered.set()
        self.release.wait(3)
        yield self.synthesize(text)


class ParallelSynth:
    """两段并发合成：第一段故意慢，验证播放仍按段号保序。"""

    name = 'parallel'
    supports_stream = True
    max_parallel = 2

    def __init__(self):
        self.started: list[int] = []
        self.lock = threading.Lock()

    def synthesize(self, text):
        return AudioClip(pcm=b'\x00\x00' * 100, sample_rate=24000)

    def stream(self, text):
        idx = {'第一句。': 0, '第二句。': 1, '第三句。': 2}.get(text, 3)
        with self.lock:
            self.started.append(idx)
        time.sleep(0.2 if idx == 0 else 0.01)
        yield AudioClip(pcm=b'\x00\x00' * (idx + 1), sample_rate=24000)


class ChunkSynth:
    """原生流式：第一块 yield 后，等播放线程真正播到它，再 yield 第二块。

    如果 speaker 把整段攒完才播，first_played 永远等不到，测试会判定失败。
    """

    name = 'chunk'
    supports_stream = True

    def __init__(self):
        self.first_played = threading.Event()
        self.blocked = threading.Event()

    def synthesize(self, text):
        return AudioClip(pcm=b'\x00\x00' * 240, sample_rate=24000)

    def stream(self, text):
        yield self.synthesize(text)
        if not self.first_played.wait(2.0):
            self.blocked.set()
        yield self.synthesize(text)


class TestAsyncSpeaker:
    def test_push_returns_before_synthesis_finishes(self):
        from vas.pipeline import StreamingSpeaker

        synth = SlowSynth(delay=0.4)
        sp = StreamingSpeaker(synth, player_cmd='/bin/true', max_seg_q=4)
        sp._play = lambda clip: FakeProc()
        t0 = time.monotonic()
        sp.push('第一句。第二句。第三句。')
        elapsed = time.monotonic() - t0
        assert elapsed < 0.2, 'push 被合成阻塞了（%.2fs）' % elapsed
        sp.finish()
        assert sp.wait(timeout=5)

    def test_play_order_is_preserved(self):
        from vas.pipeline import StreamingSpeaker

        synth = SlowSynth(delay=0.02)
        sp = StreamingSpeaker(synth, player_cmd='/bin/true', max_seg_q=8)
        played = []
        sp._play = lambda clip: (played.append(clip), FakeProc())[1]
        sp.push('第一句话比较长一些。第二句话也比较长。第三句话还是长。')
        sp.finish()
        assert sp.wait(timeout=5)
        assert len(played) == len(synth.started)
        assert len(played) >= 2

    def test_first_audio_callback(self):
        from vas.pipeline import StreamingSpeaker

        sp = StreamingSpeaker(SlowSynth(delay=0.01), player_cmd='/bin/true')
        sp._play = lambda clip: FakeProc()
        hit = threading.Event()
        sp.on_first_audio = hit.set
        sp.push('你好。')
        sp.finish()
        assert sp.wait(timeout=5)
        assert hit.wait(1), '第一块音频播放时没有回调'

    def test_stop_discards_old_turn(self):
        from vas.pipeline import StreamingSpeaker

        synth = BlockingSynth()
        sp = StreamingSpeaker(synth, player_cmd='/bin/true', max_seg_q=4)
        played = []
        sp._play = lambda clip: (played.append(clip), FakeProc())[1]
        sp.push('旧问题。')
        assert synth.entered.wait(1), '合成线程没有开始'
        sp.stop()
        sp.reset()
        synth.release.set()
        time.sleep(0.1)
        # 旧轮已被 stop 作废，不应有音频进入播放
        assert played == []

        sp.push('新问题。')
        sp.finish()
        assert sp.wait(timeout=5)
        assert len(played) >= 1

    def test_parallel_synthesis_keeps_play_order(self):
        from vas.pipeline import StreamingSpeaker

        synth = ParallelSynth()
        sp = StreamingSpeaker(synth, player_cmd='/bin/true',
                              max_seg_q=8, synth_workers=2)
        played = []
        sp._play = lambda clip: (
            played.append(len(clip.pcm) // 2), FakeProc())[1]
        sp.push('第一句。第二句。')
        sp.finish()
        assert sp.wait(timeout=5)
        assert played == [1, 2], '多线程合成后播放顺序错了: %s' % played
        assert synth.started[:2] == [0, 1], '第二段应和第一段并发提交'

    def test_multi_turn_stats(self):
        from vas.pipeline import StreamingSpeaker

        sp = StreamingSpeaker(SlowSynth(delay=0.01), player_cmd='/bin/true')
        sp._play = lambda clip: FakeProc()
        for _ in range(3):
            sp.push('你好。')
            sp.finish()
            assert sp.wait(timeout=5)
        assert sp.stats()['segments'] == 3
        assert sp.stats()['clips'] == 3

    def test_native_stream_plays_chunks_as_they_arrive(self):
        """流式后端必须边合成边播，不能等整段攒完。"""
        from vas.pipeline import StreamingSpeaker

        synth = ChunkSynth()
        sp = StreamingSpeaker(synth, player_cmd='/bin/true')
        played = []

        def fake_play(clip):
            played.append(clip)
            synth.first_played.set()
            return FakeProc()

        sp._play = fake_play
        sp.push('这是一段流式测试。')
        sp.finish()

        assert sp.wait(timeout=5)
        assert not synth.blocked.is_set(), '第一块音频没有在第二块合成前播放'
        assert len(played) == 2
