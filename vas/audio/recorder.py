# -*- coding: utf-8 -*-
"""录音模块：麦克风采集 → PCM 字节流 / WAV 文件。

支持两种模式：
  1) 阻塞式（record_to_file）：录完一段返回 WAV 路径，适合简单场景
  2) 流式（MicrophoneStream）：持续 yield 帧，适合 VAD 实时检测

设备自动探测 USB 麦克风（按卡名匹配），避免卡号漂移。
"""
from __future__ import annotations

import array
import math
import os
import select
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from typing import Iterator


def frame_rms(data: bytes) -> float:
    """一帧 16bit PCM 的 RMS，int16 刻度（0~32768）；异常帧返回 0.0。"""
    try:
        a = array.array('h')
        a.frombytes(data[:len(data) & ~1])
        if not a:
            return 0.0
        step = max(1, len(a) // 512)   # 抽稀，算得便宜
        sq = sum(v * v for v in a[::step])
        n = (len(a) + step - 1) // step
        return math.sqrt(sq / n)
    except (ValueError, OverflowError):
        return 0.0


def silence_if_quiet(frame: bytes, gate_rms: float) -> bytes:
    """音量门限：低于门限的帧换成等长静音帧。

    给打断检测用——远处低音量的人声、视频外放不该进关键词检测器；
    喂静音帧而不是跳过，保持 KWS 流时间轴连续。
    """
    if frame_rms(frame) >= gate_rms:
        return frame
    return b'\x00\x00' * (len(frame) // 2)


def find_usb_mic() -> str:
    """按卡名找 USB 麦克风设备，返回 ALSA 设备字符串（如 plughw:4,0）。

    匹配 "Webcam Smart Audio"；找不到时兜底 plughw:1,0。
    """
    try:
        out = subprocess.run(['arecord', '-l'], capture_output=True, text=True, timeout=5).stdout
        cur_card = None
        for line in out.splitlines():
            line = line.strip()
            if line.startswith('card '):
                cur_card = line.split(':')[0].split()[1]
            if cur_card and 'Webcam Smart Audio' in line:
                return 'plughw:%s,0' % cur_card
    except Exception:  # noqa: BLE001
        pass
    return 'plughw:1,0'


class MicrophoneStream:
    """麦克风流式录音：持续读帧，断流自动重启。

    用法：
      mic = MicrophoneStream(sample_rate=16000)
      mic.start()
      for frame in mic.frames():
          # 处理 frame（bytes）
          ...
      mic.stop()
    """

    def __init__(self, sample_rate: int = 16000, device: str = '', frame_ms: int = 30,
                 stall_timeout: float = 2.0):
        self.sample_rate = sample_rate
        self.device = device or find_usb_mic()
        self.frame_bytes = int(sample_rate * frame_ms / 1000) * 2   # 16bit=2字节
        self._proc: subprocess.Popen | None = None
        self._stream = None
        self._running = False
        # 采集流持续出数据（静音也是数据）；超过 stall_timeout 秒读不到
        # 任何字节即认为断流（如打断强杀播放进程导致 USB 共享设备采集
        # 冻结），自动重启采集进程，避免主线程永久阻塞在管道读上。
        self._stall_timeout = stall_timeout
        self._buf = bytearray()      # 内部缓冲：一次大块读，按帧切出
        self._restarts = 0
        # 音量实时监测：每帧算一个 RMS（0~1），保留最近 ~30 秒供 WebUI
        # 画折线。deque 追加是线程安全的，读侧直接切片即可。
        self.last_rms = 0.0
        self._levels: deque = deque(maxlen=1200)

    def _cmd(self) -> list[str]:
        """构造录音命令。"""
        if self.device.startswith(('hw:', 'plughw:', 'front:', 'default')):
            return ['arecord', '-D', self.device, '-f', 'S16_LE',
                    '-r', str(self.sample_rate), '-c', '1', '-t', 'raw', '-q']
        return ['pw-record', '--rate', str(self.sample_rate), '--channels', '1', '-a', '-']

    def _spawn(self) -> None:
        """启动录音进程，stdout 接管到管道。"""
        self._proc = subprocess.Popen(
            self._cmd(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._stream = self._proc.stdout
        self._buf.clear()

    def _teardown(self) -> None:
        """结束录音进程并关闭管道。"""
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
        self._buf.clear()

    def _restart(self) -> None:
        """断流后自动重启采集。

        实测场景：打断命中后强杀 pw-play，USB 共享音频设备的采集流冻结，
        arecord 进程还活着（卡在 ALSA wait_for_avail）但不再往管道写数据，
        读侧永久阻塞。唯一可靠的恢复方式是杀掉进程重来。
        """
        self._teardown()
        self._restarts += 1
        # 设备真坏了会反复重启，日志节流：前 5 次每条都打，之后每 50 次打一条
        if self._restarts <= 5 or self._restarts % 50 == 0:
            print('🎙️  麦克风断流，自动重启采集进程（第 %d 次）' % self._restarts, file=sys.stderr)
        try:
            self._spawn()
        except Exception as e:  # noqa: BLE001
            print('⚠️  麦克风重启失败: %s' % str(e)[:100], file=sys.stderr)
        time.sleep(0.5)   # 给设备一点恢复时间，防止设备真没了时紧密循环

    def start(self) -> None:
        """启动录音进程。"""
        if self._running:
            return
        self._spawn()
        self._running = True

    def stop(self) -> None:
        """停止录音。"""
        self._running = False
        self._teardown()

    def _read_chunk(self, timeout: float) -> bytes | None:
        """最多等 timeout 秒，有数据可读时读一次返回；超时无数据返回 None。"""
        try:
            fd = self._stream.fileno()
        except (AttributeError, OSError, ValueError):
            return None
        try:
            r, _, _ = select.select([fd], [], [], timeout)
        except (OSError, ValueError):
            return None
        if not r:
            return None
        try:
            return os.read(fd, 65536)
        except OSError:
            return None

    def _fill(self, need: int) -> bool:
        """确保内部缓冲至少凑满 need 字节；凑满返回 True。

        stall_timeout 秒内无任何字节，或管道 EOF（录音进程已退出），
        视为断流：自动重启采集进程并返回 False。
        """
        last = time.monotonic()
        while len(self._buf) < need:
            wait = self._stall_timeout - (time.monotonic() - last)
            if wait <= 0:
                self._restart()
                return False
            chunk = self._read_chunk(wait)
            if not chunk:      # None=超时无数据（断流）；b''=EOF（进程退出）
                self._restart()
                return False
            self._buf.extend(chunk)
            last = time.monotonic()
        return True

    def _take_frame(self) -> bytes:
        data = bytes(self._buf[:self.frame_bytes])
        del self._buf[:self.frame_bytes]
        self._track_level(data)
        return data

    def _track_level(self, data: bytes) -> None:
        """记录一帧的 RMS 音量（16bit PCM，归一化到 0~1）。

        兼容绕过 __init__ 构造的实例（既有测试用 __new__ 直挂属性）。
        """
        if getattr(self, '_levels', None) is None:
            return
        rms = frame_rms(data) / 32768.0
        self.last_rms = rms
        self._levels.append((time.time(), rms))

    def level_history(self, seconds: float = 30.0) -> list:
        """最近 seconds 秒的 [[ts, rms], ...]，供监控页画折线。

        deque 的追加与遍历在 CPython 下原子安全，读侧直接过滤即可。
        """
        cutoff = time.time() - max(0.0, seconds)
        return [[round(t, 3), round(v, 4)]
                for t, v in list(self._levels) if t >= cutoff]

    def frames(self) -> Iterator[bytes]:
        """持续 yield 音频帧（bytes）。断流自动重启恢复；stop() 后停止迭代。"""
        if self._stream is None:
            raise RuntimeError('未启动录音，先调用 start()')
        while self._running:
            if self._fill(self.frame_bytes):
                yield self._take_frame()

    def read_frame(self) -> bytes | None:
        """阻塞读一帧音频（约 frame_ms 毫秒），断流自愈。

        用于播报等待期间喂打断词检测；断流/异常时自动重启采集进程并返回
        None（下一次调用即恢复正常）。与 frames() 生成器交替使用同一管道，
        两者不会同时读，无竞争。
        """
        if self._stream is None or not self._running:
            return None
        if self._fill(self.frame_bytes):
            return self._take_frame()
        return None

    def drain(self) -> int:
        """丢弃已录制但尚未读取的音频，返回丢弃的字节数。

        播放提示音/播报期间主循环没有读麦克风，管道里会积压这段音频；
        恢复监听前调用本方法清掉，否则会把助手自己的声音当成用户说话。
        """
        dropped = len(self._buf)
        self._buf.clear()
        if self._stream is None or not self._running:
            return dropped
        try:
            fd = self._stream.fileno()
        except (AttributeError, OSError, ValueError):
            return dropped
        try:
            os.set_blocking(fd, False)
        except (OSError, AttributeError):
            return dropped
        try:
            while True:
                try:
                    chunk = os.read(fd, 65536)
                except (BlockingIOError, InterruptedError):
                    break
                except OSError:
                    break
                if not chunk:
                    break
                dropped += len(chunk)
        finally:
            try:
                os.set_blocking(fd, True)
            except OSError:
                pass
        return dropped

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def record_to_file(sample_rate: int = 16000, device: str = '',
                   max_sec: float = 20.0) -> str:
    """阻塞式录音：录完一段返回 WAV 文件路径。

    简单场景用这个；实时 VAD 用 MicrophoneStream。
    """
    device = device or find_usb_mic()
    fd, path = tempfile.mkstemp(suffix='.wav', prefix='rec-')
    os.close(fd)

    if device.startswith(('hw:', 'plughw:', 'front:', 'default')):
        cmd = ['arecord', '-D', device, '-f', 'S16_LE', '-r', str(sample_rate),
               '-c', '1', '-q', path]
    else:
        cmd = ['pw-record', '--rate', str(sample_rate), '--channels', '1', path]

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print('🎙  录音中…说完按回车结束（最长 %.0fs）' % max_sec, file=sys.stderr)
    start = time.time()

    def killer():
        time.sleep(max_sec)
        if proc.poll() is None:
            proc.terminate()

    t = threading.Thread(target=killer, daemon=True)
    t.start()
    try:
        sys.stdin.readline()   # 阻塞等回车
    except KeyboardInterrupt:
        proc.terminate()
    if proc.poll() is None:
        proc.terminate()
    proc.wait(timeout=10)
    print('⏱  录音时长 %.1fs' % (time.time() - start), file=sys.stderr)
    return path