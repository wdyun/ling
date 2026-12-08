# -*- coding: utf-8 -*-
"""流式播报管道：文本增量进来 → 边合成边播，全程不断流。

架构（生产者-消费者）：
  push(text)  ← 主线程把 LLM 增量文本塞进来（可能只到半句话）
      │
      ▼ 缓冲到完整句子才切一段
  合成线程    ← synth.stream(seg) 逐块 yield AudioClip（CosyVoice 原生流式）
      │           每块约 2s 音频，合成只需 ~1s，天然领先播放
      ▼ queue（深度 max_q）
  播放线程    ← pw-play 逐块播放；块与块之间几乎无间隙

与旧方式的区别：
  旧：等 LLM 全部说完 → 整句合成 7s → 播 → 下一句再等 3s（段间卡顿）
  新：LLM 吐字 → 凑一句 → 2s 内出第一块音频 → 块块相接连续播

打断：stop() 立即终止当前播放并清空队列（供触发词/用户插话用）。
"""
from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from .tts.base import Synthesizer
from .segment import clean_for_speech

log = logging.getLogger('vas.pipeline')

# 切段标点：逗号、句号、问号等都可以切段送合成。
# 目标每段 ~15 字（首段 ~10 字），在标点处切保持语气连贯；
# 长时间等不到标点时按硬上限强切，避免憋着不出声。
_SPLIT_CHARS = frozenset('，,。！？!?；;：:、\n')
_MIN_SEG = 3        # 段最短字数（"好的，"这类带标点的短句可以单独合成）
_FIRST_TARGET = 10  # 首段目标字数上限
_SEG_TARGET = 15    # 后续段目标字数
_FORCE_MARGIN = 8   # 超出目标这么多字仍无标点 → 强切


class StreamingSpeaker:
    """流式播报：增量文本进，连续音频出。线程安全。"""

    def __init__(self, synth: Synthesizer, player_cmd: str = 'pw-play',
                 max_q: int = 8, max_seg_q: int = 4,
                 synth_workers: int | None = None,
                 player=None):
        self.synth = synth
        # 可选播放后端：None=子进程（既有行为）；传入 MiniaudioPlayer 等
        # 提供 spawn(clip)->Popen兼容句柄 的对象时走该后端（跨平台）。
        self.player = player
        # 原生流式后端：单段逐块合成/播，首块延迟最低；
        # 整段后端：切小段 + 多 worker 并行合成，吞吐最高。
        self.native_stream = bool(getattr(synth, 'supports_stream', False))
        self.cmd = player_cmd
        self.max_q = max_q
        self.max_seg_q = max(1, max_seg_q)
        self.synth_workers = max(
            1, synth_workers or getattr(synth, 'max_parallel', 1))
        self._executor_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=self.synth_workers,
            thread_name_prefix='vas-synth')
        self._buf = ''
        self._seg_no = 0      # 本轮已切段数：首段用更小的目标字数
        self._q: queue.Queue = queue.Queue(maxsize=max_q)
        self._seg_q: queue.Queue = queue.Queue(maxsize=self.max_seg_q)
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()
        self._done = threading.Event()
        # 每轮一个 turn id：stop/reset 后旧合成结果自动作废，不会串到下一轮
        self._turn = 0
        self._finished = False
        self._state_lock = threading.RLock()
        self._first_audio_turns: set[int] = set()
        # 每轮合成/播放计数：用于识别“所有后端都没出声”
        self._turn_clips = 0
        self._turn_synth_errors = 0
        #: 本轮第一块音频真正开始播放时回调（用于延迟统计）
        self.on_first_audio = None
        self._stats = {'segments': 0, 'clips': 0, 'synth_errors': 0}
        self._stats_lock = threading.Lock()
        self._synth_worker = threading.Thread(target=self._synth_run, daemon=True)
        self._play_worker = threading.Thread(target=self._run, daemon=True)
        self._synth_worker.start()
        self._play_worker.start()
        
        # 预加载快速应答音频（安装成包时可能没有 assets，需容错）
        # wake/ 子目录的唤醒应答随机选一个播放；顶层的是确认语前缀匹配用
        # 全部用 CosyVoice"中文女"录制（wav/mp3 均可），与正文播报音色一致
        import os
        audio_dir = os.path.join(os.path.dirname(__file__), '..', 'assets', 'audio')
        self._quick_replies: dict[str, str] = {}
        self._wake_replies: list[str] = []
        exts = ('.mp3', '.wav')
        if os.path.isdir(audio_dir):
            for name in os.listdir(audio_dir):
                p = os.path.join(audio_dir, name)
                if os.path.isfile(p) and name.lower().endswith(exts):
                    self._quick_replies[os.path.splitext(name)[0]] = p
            wake_dir = os.path.join(audio_dir, 'wake')
            if os.path.isdir(wake_dir):
                self._wake_replies = [
                    os.path.join(wake_dir, f) for f in os.listdir(wake_dir)
                    if f.lower().endswith(exts)]

    # ── 主线程接口 ──

    def play_wake_reply(self, tick=None) -> bool:
        """随机播放一个唤醒应答（wake/ 目录里的音频）。"""
        import random
        if not self._wake_replies:
            log.warning('唤醒应答：没有可用音频（assets/audio/wake/ 为空），'
                        '请检查安装完整性')
            return False
        path = random.choice(self._wake_replies)
        t0 = time.time()
        try:
            proc = self._spawn(path)
            if proc is None:
                return False
            deadline = time.time() + 5.0
            while proc.poll() is None:
                if tick is not None:
                    try:
                        tick()
                    except Exception:  # noqa: BLE001
                        pass
                if time.time() > deadline:
                    proc.terminate()
                    log.warning('唤醒应答播放超时（>5s）已终止: %s',
                                os.path.basename(path))
                    return False
                time.sleep(0.02)
            rc = proc.returncode
            cost = time.time() - t0
            if rc == 0:
                log.info('唤醒应答已播放: %s（%.1fs, %s）',
                         os.path.basename(path), cost, self.cmd)
            else:
                log.error('唤醒应答播放失败: %s（rc=%s, %.1fs, cmd=%s）',
                          os.path.basename(path), rc, cost, self.cmd)
            return rc == 0
        except Exception as e:  # noqa: BLE001
            log.error('唤醒应答播放异常: %s: %s（cmd=%s）',
                      type(e).__name__, e, self.cmd)
            return False

    def play_quick_reply(self, text: str, tick=None) -> bool:
        """播放预录的快速应答（如"好的"、"我在"）。返回是否成功。

        tick: 播放期间周期性回调（例如清空麦克风缓冲，避免把应答录进去）。
        """
        if self._stop.is_set():
            return False
        if text not in self._quick_replies:
            return False
        path = self._quick_replies[text]
        proc = None
        try:
            proc = self._spawn(path)
            if proc is None:
                return False
            deadline = time.time() + 5.0
            while proc.poll() is None:
                if tick is not None:
                    try:
                        tick()
                    except Exception:  # noqa: BLE001
                        pass
                if time.time() > deadline:
                    raise subprocess.TimeoutExpired(cmd=self.cmd, timeout=5.0)
                time.sleep(0.02)
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1)
                except Exception:  # noqa: BLE001
                    pass
            return False
        except Exception:  # noqa: BLE001
            return False

    def classify_quick_prefix(self, text: str) -> tuple[bool, str | None]:
        """判断文本开头能否确定命中预录应答。

        返回 (是否已确定, 命中的应答)。返回 (False, None) 表示当前文本
        仍可能是某个应答的前缀（如只收到"好"），调用方应继续累积。
        """
        if not text:
            return False, None
        for quick in sorted(self._quick_replies, key=len, reverse=True):
            if text.startswith(quick):
                return True, quick
        if any(q.startswith(text) for q in self._quick_replies):
            return False, None
        return True, None

    def play_quick_ack(self, text: str) -> str:
        """回复若以预录应答开头，先播放它并返回剩余文本。

        例：'明白，我来查天气' → 播放预录的"明白"，返回 '我来查天气'。
        没有匹配或播放失败时原样返回，交给 TTS 正常合成。
        """
        if not text:
            return text
        # 先匹配更长前缀，避免"知道了"被"知道"之类抢先
        for quick in sorted(self._quick_replies, key=len, reverse=True):
            if text.startswith(quick):
                if self.play_quick_reply(quick):
                    return text[len(quick):].lstrip('，,。.！!？?、:： \n')
                break
        return text

    def push(self, text: str) -> None:
        """推送增量文本（可半句）。按标点切段，交给后台合成线程。

        关键点：切段后只把文本放进 _seg_q，不在这里等合成。这样 LLM
        读取、TTS 合成、播放三段真正并行，慢后端也不会阻塞下一段文本。
        """
        if self._stop.is_set() or not text:
            return
        with self._state_lock:
            if self._finished:
                # 上一轮已 finish，再次 push 视为新一轮
                self._turn += 1
                self._finished = False
                self._done.clear()
                self._turn_clips = 0
                self._turn_synth_errors = 0
            turn = self._turn
            self._buf += text
            segs = []
            while True:
                seg = self._cut_seg()
                if seg is None:
                    break
                segs.append(seg)
        for seg in segs:
            if self._stop.is_set():
                break
            self._seg_q.put((turn, seg))

    def _cut_seg(self) -> str | None:
        """从缓冲区切出一段；字数不够或标点不合适时返回 None（再等等）。

        两种策略：
          - 整段后端：切得碎（首段 ~10 字、后续 ~15 字），方便多 worker 并行；
          - 原生流式后端：切得大（首段 ~24 字、后续 ~48 字），减少请求次数，
            真正的低延迟由合成器内部逐块 yield 提供。
        """
        buf = self._buf
        if self.native_stream:
            target = 24 if self._seg_no == 0 else 48
            hard = target + 24
            ok_upper = hard
            min_chars = 4
        else:
            target = _FIRST_TARGET if self._seg_no == 0 else _SEG_TARGET
            hard = target + _FORCE_MARGIN
            ok_upper = target + 6
            min_chars = _MIN_SEG
        # 所有切段标点的位置
        cuts = [i for i, ch in enumerate(buf) if ch in _SPLIT_CHARS]
        # 候选：目标字数附近（且不太短）的标点。
        # 首段取最早标点，让第一块音频尽快出来；后续段取最晚标点，
        # 保持语气完整、减少碎段。
        ok = [c for c in cuts if min_chars <= c + 1 <= ok_upper]
        if ok:
            c = ok[0] if self._seg_no == 0 else ok[-1]
            seg, self._buf = buf[:c + 1], buf[c + 1:]
        elif len(buf) >= hard:
            # 标点太密/太早或根本没有：按硬上限强切
            seg, self._buf = buf[:hard], buf[hard:]
        else:
            return None
        self._seg_no += 1
        return seg.strip() or None

    def finish(self) -> None:
        """通知本轮文本结束：flush 残余 + 放入轮次结束标记。

        哨兵经过「文本队列 → 合成线程 → 音频队列」两段流水线，
        只有本轮所有文本都合成并播放完，播放线程才会置 _done。
        """
        # 已经被 stop() 打断：不要清掉 _done，否则调用方再 wait() 会卡满超时。
        if self._stop.is_set():
            return
        with self._state_lock:
            turn = self._turn
            self._finished = True
            self._done.clear()
            pending = []
            if self._buf.strip():
                pending.append(self._buf.strip())
            self._buf = ''
            self._seg_no = 0   # 下一轮重新从“首段”目标算起
        for seg in pending:
            self._seg_q.put((turn, seg))
        self._seg_q.put((turn, None))

    def wait(self, timeout: float | None = None) -> bool:
        """等待播放完成。返回是否正常结束。

        若本轮所有段都合成失败、一个音频块都没播出来，返回 False，
        让上层能把“没出声”记录成错误，而不是当作成功。
        """
        ok = self._done.wait(timeout)
        with self._state_lock:
            if self._turn_synth_errors and not self._turn_clips:
                return False
        return bool(ok)

    def stop(self) -> None:
        """打断：终止当前播放、清空两级队列，并让旧合成结果作废。"""
        self._stop.set()
        with self._state_lock:
            self._turn += 1          # 旧 turn 的合成结果全部丢弃
            self._finished = True
            self._buf = ''
            self._seg_no = 0
            self._done.set()
        self._replace_executor()
        with self._proc_lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except Exception:  # noqa: BLE001
                    pass
        # 清空文本队列（可能正被 push 阻塞，清空可以解除背压）
        try:
            while True:
                self._seg_q.get_nowait()
        except queue.Empty:
            pass
        # 清空音频队列，释放临时文件
        try:
            while True:
                item = self._q.get_nowait()
                if isinstance(item, tuple) and item[1] is not None:
                    item[1].cleanup()
        except queue.Empty:
            pass

    def reset(self) -> None:
        """打断后复用：清状态，恢复可推送。"""
        self.stop()
        with self._state_lock:
            self._stop.clear()
            self._finished = False
            self._buf = ''
            self._seg_no = 0
            self._done.clear()
            self._first_audio_turns.clear()
            self._turn_clips = 0
            self._turn_synth_errors = 0

    # ── 内部 ──

    def _enqueue(self, seg: str) -> None:
        """兼容旧接口：把一段文本放入合成队列（不在这里合成）。"""
        with self._state_lock:
            turn = self._turn
        self._seg_q.put((turn, seg))

    def stats(self) -> dict:
        with self._stats_lock:
            return dict(self._stats)

    def _replace_executor(self) -> None:
        """打断后换新线程池，旧请求继续跑但不再阻塞下一轮。"""
        with self._executor_lock:
            old = self._executor
            self._executor = ThreadPoolExecutor(
                max_workers=self.synth_workers,
                thread_name_prefix='vas-synth')
        old.shutdown(wait=False, cancel_futures=True)

    def _synth_one(self, seg: str) -> list:
        """合成一个文本段；返回该段的音频块列表（保持段内顺序）。"""
        seg = clean_for_speech(seg)
        if not seg.strip():
            return []
        with self._stats_lock:
            self._stats['segments'] += 1
        clips = []
        try:
            for clip in self.synth.stream(seg):
                clips.append(clip)
        except Exception as e:  # noqa: BLE001
            with self._stats_lock:
                self._stats['synth_errors'] += 1
            with self._state_lock:
                self._turn_synth_errors += 1
            for clip in clips:
                clip.cleanup()
            sys.stderr.write('[speaker 合成失败] %s\n' % str(e)[:120])
            return []
        if not clips:
            # 后端没抛异常但也没返回音频：同样视为这轮没出声
            with self._stats_lock:
                self._stats['synth_errors'] += 1
            with self._state_lock:
                self._turn_synth_errors += 1
        return clips

    def _collect(self, fut, turn: int) -> None:
        """等一个段合成完，把音频块按顺序送播放队列。

        等待期间每 200ms 检查一次 stop/turn，保证打断时合成线程能及时
        放弃旧请求，而不是一直卡在 HTTP 上。
        """
        while True:
            try:
                clips = fut.result(timeout=0.2)
                break
            except FutureTimeout:
                if self._stop.is_set() or turn != self._turn:
                    return
            except Exception:  # noqa: BLE001
                return
        for clip in clips:
            if self._stop.is_set() or turn != self._turn:
                clip.cleanup()
                continue
            self._q.put((turn, clip))

    def _synth_run(self) -> None:
        """合成调度入口：按后端能力选择流式或分段并行。"""
        if self.native_stream:
            self._synth_run_stream()
        else:
            self._synth_run_segments()

    def _synth_run_stream(self) -> None:
        """原生流式后端：一次只处理一段，逐块合成、逐块送播。

        流式后端自己会连续 yield 音频，不需要也不能用多线程并行（并行会
        打乱同一句话的语气和节奏）。这里串行喂段，播放线程同时消费，
        首块音频出来就能播。
        """
        while True:
            item = self._seg_q.get()
            if item is None:
                continue
            turn, seg = item
            if turn != self._turn or self._stop.is_set():
                continue
            if seg is None:
                # 本轮文本结束
                if not self._stop.is_set() and turn == self._turn:
                    self._q.put((turn, None))
                continue
            self._stream_one(seg, turn)

    def _stream_one(self, seg: str, turn: int) -> None:
        """合成一段并把音频块立即送入播放队列（流式后端专用）。"""
        seg = clean_for_speech(seg)
        if not seg.strip():
            return
        with self._stats_lock:
            self._stats['segments'] += 1
        got = 0
        aborted = False
        try:
            for clip in self.synth.stream(seg):
                if self._stop.is_set() or turn != self._turn:
                    clip.cleanup()
                    aborted = True
                    break
                self._q.put((turn, clip))
                got += 1
        except Exception as e:  # noqa: BLE001
            with self._stats_lock:
                self._stats['synth_errors'] += 1
            with self._state_lock:
                self._turn_synth_errors += 1
            sys.stderr.write('[speaker 流式合成失败] %s\n' % str(e)[:120])
            return
        if got == 0 and not aborted:
            # 后端没抛异常但也没返回音频：同样视为这轮没出声
            with self._stats_lock:
                self._stats['synth_errors'] += 1
            with self._state_lock:
                self._turn_synth_errors += 1

    def _synth_run_segments(self) -> None:
        """整段合成后端：段文本提交线程池，按段号顺序收集音频。"""
        pending: list = []
        pending_turn: int | None = None
        while True:
            item = self._seg_q.get()
            if item is None:
                continue
            turn, seg = item
            if turn != self._turn or self._stop.is_set():
                continue
            if pending_turn is not None and turn != pending_turn:
                # 旧轮：取消未开始的，丢弃已完成的临时音频
                for fut in pending:
                    fut.cancel()
                    if fut.done() and not fut.cancelled():
                        try:
                            for clip in fut.result():
                                clip.cleanup()
                        except Exception:  # noqa: BLE001
                            pass
                pending.clear()
            pending_turn = turn
            if seg is None:
                # 本轮文本结束：先把已提交的段按顺序收完
                while pending:
                    self._collect(pending.pop(0), turn)
                if not self._stop.is_set() and turn == self._turn:
                    self._q.put((turn, None))
                pending_turn = None
                continue
            with self._executor_lock:
                executor = self._executor
            pending.append(executor.submit(self._synth_one, seg))
            # 限制在途段数：2 个 worker 时最多 4 段排队
            while len(pending) >= self.synth_workers * 2:
                self._collect(pending.pop(0), turn)

    def _run(self) -> None:
        """播放线程：逐块播放，块间隙最小化。

        线程常驻：处理完一轮的结束标记（置 _done）后继续等待下一轮，
        单个 clip 的异常不会杀死线程。
        """
        while True:
            item = self._q.get()
            if item is None:
                continue
            turn, clip = item
            if clip is None:
                # 只认当前轮的结束标记，旧轮哨兵不能提前唤醒 wait()
                if turn == self._turn and not self._stop.is_set():
                    self._done.set()
                continue
            if turn != self._turn or self._stop.is_set():
                clip.cleanup()
                continue
            try:
                proc = self._play(clip)
                if proc is None:
                    clip.cleanup()
                    continue
                with self._stats_lock:
                    self._stats['clips'] += 1
                with self._proc_lock:
                    self._proc = proc
                with self._state_lock:
                    first = turn not in self._first_audio_turns
                    if first:
                        self._first_audio_turns.add(turn)
                if first and callable(self.on_first_audio):
                    try:
                        self.on_first_audio()
                    except Exception:  # noqa: BLE001
                        pass
                # 竞态兜底：stop() 可能在取 clip 之后、起进程之前调用
                if self._stop.is_set():
                    try:
                        proc.terminate()
                    except Exception:  # noqa: BLE001
                        pass
                rc = proc.wait()
                if not self._stop.is_set():
                    with self._state_lock:
                        if rc in (None, 0):
                            self._turn_clips += 1
                        else:
                            self._turn_synth_errors += 1
                with self._proc_lock:
                    self._proc = None
                # 文件型 clip 播完即删
                clip.cleanup()
            except Exception as e:  # noqa: BLE001
                sys.stderr.write('[speaker 播放异常] %s\n' % str(e)[:120])

    def _play(self, clip) -> subprocess.Popen | None:
        """起播放进程（非阻塞），返回句柄。"""
        import os
        import tempfile
        import wave
        if clip.path:
            return self._spawn(clip.path)
        if not clip.pcm:
            return None
        fd, path = tempfile.mkstemp(suffix='.wav', prefix='spk-')
        with os.fdopen(fd, 'wb') as f:
            with wave.open(f, 'wb') as w:
                w.setnchannels(clip.channels)
                w.setsampwidth(clip.sample_width)
                w.setframerate(clip.sample_rate)
                w.writeframes(clip.pcm)
        # 记录落盘路径，播放线程结束后由 clip.cleanup() 删除，避免临时文件堆积
        clip.path = path
        return self._spawn(path)

    def _spawn(self, path: str) -> subprocess.Popen | None:
        # 注入了跨平台播放器（miniaudio）时走它；否则子进程（既有行为）。
        if self.player is not None:
            try:
                from .tts.base import AudioClip
                return self.player.spawn(AudioClip(path=path))
            except Exception as e:  # noqa: BLE001
                sys.stderr.write('[speaker 播放启动失败] %s\n' % str(e)[:120])
                return None
        try:
            return subprocess.Popen(
                [self.cmd, path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[speaker 播放启动失败] %s\n' % str(e)[:120])
            return None