# -*- coding: utf-8 -*-
"""miniaudio 跨平台音频后端（Windows / macOS / Linux 通用）。

零系统依赖：miniaudio 的 wheel 自带 WASAPI / CoreAudio / ALSA / PulseAudio
后端与 MP3 / FLAC / WAV / Vorbis 解码器，``pip install miniaudio`` 即用，
无需另装 PortAudio。

本模块提供与子进程后端（``player.AudioPlayer`` / ``recorder.MicrophoneStream``）
接口兼容的实现，便于按平台 / 配置无缝切换：

  - :class:`MiniaudioPlayer` : play / play_stream / play_async / spawn / stop
  - :class:`MiniaudioMic`    : start / stop / frames / read_frame / drain / level
  - :func:`is_available` / :func:`resolve_backend` / :func:`make_player` / :func:`make_mic`

回退策略（回归安全）：``auto`` 下若为 Linux 且子进程工具（pw-play/aplay/
arecord/pw-record）齐全，仍走子进程后端（保持既有行为不变）；其余平台或
工具缺失时才启用 miniaudio。显式 ``subprocess`` 永远子进程，``miniaudio``
不可用时降级子进程。
"""
from __future__ import annotations

import array
import shutil
import sys
import threading
import time
from collections import deque
from typing import Iterator

from ..tts.base import AudioClip
from .recorder import frame_rms

#: 播放/采集默认采样率（TTS 输出常见值）
_DEFAULT_RATE = 24000


# --------------------------------------------------------------------------
# 后端探测与选择
# --------------------------------------------------------------------------

def is_available() -> bool:
    """miniaudio 是否可导入（不要求已有音频设备）。"""
    try:
        import miniaudio  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _subprocess_tools_present() -> bool:
    """Linux 子进程后端的播放/采集工具是否齐全。"""
    return any(shutil.which(t)
               for t in ('pw-play', 'aplay', 'arecord', 'pw-record'))


def resolve_backend(name: str = 'auto') -> str:
    """解析后端名，返回 'subprocess' 或 'miniaudio'。

    - 'subprocess' : 强制子进程（既有行为）。
    - 'miniaudio'  : 强制 miniaudio；不可用时降级 'subprocess'。
    - 'auto'       : Linux 且子进程工具齐全 -> 'subprocess'（回归安全）；
                     否则 miniaudio 可用则 'miniaudio'，再否则 'subprocess'。
    """
    name = (name or 'auto').strip().lower()
    if name == 'subprocess':
        return 'subprocess'
    if name == 'miniaudio':
        return 'miniaudio' if is_available() else 'subprocess'
    # auto
    if is_available():
        if sys.platform.startswith('linux') and _subprocess_tools_present():
            return 'subprocess'
        return 'miniaudio'
    return 'subprocess'


# --------------------------------------------------------------------------
# 播放：模拟 subprocess.Popen 句柄 + 播放器
# --------------------------------------------------------------------------

class _PlaybackHandle:
    """模拟 ``subprocess.Popen`` 的播放句柄。

    暴露 ``poll() / wait() / terminate() / kill() / returncode``，使
    ``StreamingSpeaker`` 等只依赖 Popen 协议的调用方无需改动即可切换后端。
    """

    def __init__(self, pcm: bytes, sample_rate: int, channels: int,
                 sample_width: int = 2, backends=None):
        self._pcm = pcm
        self._sr = max(1, int(sample_rate))
        self._ch = max(1, int(channels))
        self._sw = max(1, int(sample_width))
        self._backends = backends
        self._done = threading.Event()
        self._stop = threading.Event()
        self.returncode: int | None = None
        self._dev = None
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name='vas-ma-play')
        self._thread.start()

    # -- Popen 协议 --
    def poll(self) -> int | None:
        return self.returncode if self._done.is_set() else None

    def wait(self, timeout: float | None = None) -> int | None:
        self._done.wait(timeout)
        return self.returncode

    def terminate(self) -> None:
        self._stop.set()
        dev = self._dev
        if dev is not None:
            try:
                dev.stop()
            except Exception:  # noqa: BLE001
                pass

    def kill(self) -> None:
        self.terminate()

    # -- 内部 --
    def _run(self) -> None:
        try:
            import miniaudio as ma
            frame_bytes = self._sw * self._ch
            total = (len(self._pcm) // frame_bytes) * frame_bytes
            if total <= 0:
                self.returncode = 0
                return
            # 生成器按设备请求的帧数出块，块与块无缝衔接。
            # 注意：need 必须在生成器内部初始化——`need = yield a` 会把它
            # 变成生成器局部变量，闭包里的同名变量读不到（UnboundLocalError）。
            def gen():
                pos = 0
                need = max(1, int(self._sr * 0.02))  # 首块默认 20ms
                while pos < total:
                    if self._stop.is_set():
                        return
                    take = min(need, (total - pos) // frame_bytes)
                    raw = self._pcm[pos:pos + take * frame_bytes]
                    pos += take * frame_bytes
                    a = array.array('h')
                    a.frombytes(raw)
                    need = yield a

            g = gen()
            next(g)  # prime：miniaudio 要求生成器先启动
            self._dev = ma.PlaybackDevice(
                output_format=ma.SampleFormat.SIGNED16,
                nchannels=self._ch, sample_rate=self._sr,
                buffersize_msec=20, backends=self._backends, app_name='vas')
            self._dev.start(g)
            # 等生成器耗尽（正常播完）或被 stop
            while not self._stop.is_set():
                if self._dev is not None and not getattr(self._dev, 'running', False):
                    break
                time.sleep(0.01)
            self.returncode = 0
        except Exception:  # noqa: BLE001
            self.returncode = 1
        finally:
            try:
                if self._dev is not None:
                    self._dev.close()
            except Exception:  # noqa: BLE001
                pass
            self._done.set()


class MiniaudioPlayer:
    """miniaudio 播放器，接口对齐 :class:`player.AudioPlayer`。

    用法与 AudioPlayer 一致：play / play_stream / play_async；
    另提供 spawn(path) 与 stop() 供流式播报与打断使用。
    """

    def __init__(self, command: str = '', device: str = '', backends=None):
        self.command = command  # 保留参数以兼容 AudioPlayer 构造签名
        self.device = device
        self.backends = backends  # None=自动；可传 [Backend.NULL] 等强制后端
        self._handle: _PlaybackHandle | None = None
        self._lock = threading.Lock()

    # -- 解码/转换工具 --
    @staticmethod
    def _clip_to_s16(clip: AudioClip) -> tuple[bytes, int, int]:
        """把 AudioClip 转成 (s16 PCM, 采样率, 声道)。"""
        if clip.path:
            import miniaudio as ma
            dec = ma.decode_file(clip.path, output_format=ma.SampleFormat.SIGNED16,
                                 nchannels=1, sample_rate=_DEFAULT_RATE)
            return bytes(dec.samples), dec.sample_rate, dec.nchannels
        pcm = clip.pcm or b''
        sw = clip.sample_width or 2
        if sw != 2:
            # 非 16bit：转成 s16（常见 32bit float / 24bit 场景兜底）
            import miniaudio as ma
            fmt = (ma.SampleFormat.FLOAT32 if sw == 4
                   else ma.SampleFormat.SIGNED16)
            out = ma.convert_frames(fmt, clip.channels or 1, clip.sample_rate,
                                    pcm, ma.SampleFormat.SIGNED16, 1,
                                    clip.sample_rate)
            return bytes(out), clip.sample_rate, 1
        return pcm, clip.sample_rate, clip.channels or 1

    def spawn(self, clip: AudioClip) -> _PlaybackHandle | None:
        """异步播放，返回 Popen 兼容句柄（调用方负责 wait/terminate）。"""
        try:
            pcm, sr, ch = self._clip_to_s16(clip)
        except Exception:  # noqa: BLE001
            return None
        if not pcm:
            return None
        with self._lock:
            self._handle = _PlaybackHandle(pcm, sr, ch, backends=self.backends)
            return self._handle

    def stop(self) -> None:
        """打断当前播放。"""
        with self._lock:
            h = self._handle
        if h is not None:
            h.terminate()

    def play(self, clip: AudioClip) -> bool:
        h = self.spawn(clip)
        if h is None:
            return False
        h.wait(timeout=120)
        return h.returncode == 0

    def play_stream(self, chunks: Iterator[AudioClip]) -> bool:
        got = False
        for clip in chunks:
            if self.play(clip):
                got = True
        return got

    def play_async(self, clip: AudioClip) -> _PlaybackHandle | None:
        return self.spawn(clip)


# --------------------------------------------------------------------------
# 采集：接口对齐 recorder.MicrophoneStream
# --------------------------------------------------------------------------

class MiniaudioMic:
    """miniaudio 麦克风流式录音，接口对齐 :class:`recorder.MicrophoneStream`。

    通过 CaptureDevice 回调把帧推入内部缓冲，``frames()``/``read_frame()``
    按帧取出；``drain()`` 清空未读音频；``last_rms``/``level_history()`` 供监控。
    """

    def __init__(self, sample_rate: int = 16000, device: str = '',
                 frame_ms: int = 30, stall_timeout: float = 2.0, backends=None):
        self.sample_rate = sample_rate
        self.device = device  # miniaudio 用默认采集设备；名称仅作日志/匹配提示
        self.backends = backends  # None=自动；可传 [Backend.NULL] 等强制后端
        self.frame_ms = frame_ms
        self.frame_bytes = max(2, int(sample_rate * frame_ms / 1000) * 2)
        self._dev = None
        self._running = False
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._has_data = threading.Event()
        self._stall_timeout = stall_timeout
        self.last_rms = 0.0
        self._levels: deque = deque(maxlen=1200)

    # -- 生命周期 --
    def start(self) -> None:
        if self._running:
            return
        import miniaudio as ma

        def cb():
            while True:
                samples = yield None
                b = samples.tobytes()
                with self._lock:
                    self._buf.extend(b)
                self._has_data.set()
                self._track_level(b)

        g = cb()
        next(g)  # prime
        self._dev = ma.CaptureDevice(
            input_format=ma.SampleFormat.SIGNED16, nchannels=1,
            sample_rate=self.sample_rate,
            buffersize_msec=max(10, self.frame_ms),
            backends=self.backends, app_name='vas')
        self._dev.start(g)
        self._running = True

    def stop(self) -> None:
        self._running = False
        dev, self._dev = self._dev, None
        if dev is not None:
            try:
                dev.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                dev.close()
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            self._buf.clear()

    # -- 取帧 --
    def _wait_frame(self) -> bool:
        """等到缓冲至少有一帧；超时返回 False。"""
        deadline = time.monotonic() + self._stall_timeout
        while True:
            with self._lock:
                if len(self._buf) >= self.frame_bytes:
                    return True
            if time.monotonic() >= deadline:
                return False
            self._has_data.wait(0.05)
            self._has_data.clear()

    def _take_frame(self) -> bytes:
        with self._lock:
            data = bytes(self._buf[:self.frame_bytes])
            del self._buf[:self.frame_bytes]
        return data

    def frames(self) -> Iterator[bytes]:
        if not self._running:
            raise RuntimeError('未启动录音，先调用 start()')
        while self._running:
            if self._wait_frame():
                yield self._take_frame()

    def read_frame(self) -> bytes | None:
        if not self._running:
            return None
        if self._wait_frame():
            return self._take_frame()
        return None

    def drain(self) -> int:
        with self._lock:
            dropped = len(self._buf)
            self._buf.clear()
        return dropped

    # -- 音量监测 --
    def _track_level(self, data: bytes) -> None:
        if getattr(self, '_levels', None) is None:
            return
        rms = frame_rms(data) / 32768.0
        self.last_rms = rms
        self._levels.append((time.time(), rms))

    def level_history(self, seconds: float = 30.0) -> list:
        cutoff = time.time() - max(0.0, seconds)
        return [[round(t, 3), round(v, 4)]
                for t, v in list(self._levels) if t >= cutoff]

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


# --------------------------------------------------------------------------
# 工厂
# --------------------------------------------------------------------------

def make_player(backend: str = 'auto', command: str = 'pw-play', backends=None):
    """按后端构造播放器：子进程 AudioPlayer 或 MiniaudioPlayer。"""
    resolved = resolve_backend(backend)
    if resolved == 'miniaudio':
        return MiniaudioPlayer(command=command, backends=backends)
    from .player import AudioPlayer
    return AudioPlayer(command)


def make_mic(backend: str = 'auto', sample_rate: int = 16000, device: str = '',
             frame_ms: int = 30, stall_timeout: float = 2.0, backends=None):
    """按后端构造麦克风流：子进程 MicrophoneStream 或 MiniaudioMic。"""
    resolved = resolve_backend(backend)
    if resolved == 'miniaudio':
        return MiniaudioMic(sample_rate=sample_rate, device=device,
                            frame_ms=frame_ms, stall_timeout=stall_timeout,
                            backends=backends)
    from .recorder import MicrophoneStream
    return MicrophoneStream(sample_rate=sample_rate, device=device,
                            frame_ms=frame_ms, stall_timeout=stall_timeout)