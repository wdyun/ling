# -*- coding: utf-8 -*-
"""硬件探测与自动调参。

目标：同一份代码在「只有 CPU 的小机器」和「带独显的工作站」上都能跑，
并且尽量按硬件能力选择缓冲区、分段长度、ASR 设备等参数。

只依赖标准库，不 import torch；因此启动阶段调用它不会初始化 CUDA。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from typing import Any


@dataclass
class GPUInfo:
    """单块 GPU 的静态信息与实时显存。"""

    name: str
    total_mb: int = 0
    free_mb: int = 0
    used_mb: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareProfile:
    """机器硬件快照。"""

    cpu_cores: int = 1
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    gpus: list[GPUInfo] = field(default_factory=list)
    platform: str = ''

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpus)

    @property
    def gpu_free_mb(self) -> int:
        """所有 GPU 中最大的空闲显存（MB）。

        取最大值而不是总和：模型通常只能放在一张卡上，单卡余量才是
        能否再加载模型的真实约束。
        """
        return max((g.free_mb for g in self.gpus), default=0)

    @property
    def gpu_total_mb(self) -> int:
        return sum(g.total_mb for g in self.gpus)

    def to_dict(self) -> dict[str, Any]:
        return {
            'cpu_cores': self.cpu_cores,
            'ram_total_mb': self.ram_total_mb,
            'ram_available_mb': self.ram_available_mb,
            'gpus': [g.to_dict() for g in self.gpus],
            'gpu_free_mb': self.gpu_free_mb,
            'gpu_total_mb': self.gpu_total_mb,
            'platform': self.platform,
        }

    def summary(self) -> str:
        parts = ['CPU %d 核' % self.cpu_cores]
        if self.ram_total_mb:
            parts.append('内存 %.1fG' % (self.ram_total_mb / 1024.0))
        if self.gpus:
            parts.append('GPU ' + ', '.join(
                '%s %d/%dMB' % (g.name, g.free_mb, g.total_mb)
                for g in self.gpus))
        else:
            parts.append('无独显')
        return ' / '.join(parts)


@dataclass
class Tuning:
    """根据硬件推导出的运行时参数。"""

    seg_chars: int = 16
    prefetch: int = 2
    max_q: int = 8
    frame_ms: int = 20
    asr_device: str = 'cpu'
    tts_priority: str = 'latency'
    reason: str = ''

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_meminfo_darwin() -> tuple[int, int]:
    """macOS 内存：sysctl 取总量，vm_stat 估算可用（free+inactive 页）。"""
    total = avail = 0
    try:
        out = subprocess.run(['sysctl', '-n', 'hw.memsize'],
                             capture_output=True, text=True, timeout=3).stdout.strip()
        if out.isdigit():
            total = int(out) // (1024 * 1024)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        out = subprocess.run(['vm_stat'], capture_output=True, text=True,
                             timeout=3).stdout
        page_size = 4096
        m = re.search(r'page size of (\d+) bytes', out)
        if m:
            page_size = int(m.group(1))
        pages: dict[str, int] = {}
        for line in out.splitlines():
            key, _, rest = line.partition(':')
            rest = rest.strip().rstrip('.')
            if rest.isdigit():
                pages[key.strip()] = int(rest)
        avail = ((pages.get('Pages free', 0) + pages.get('Pages inactive', 0))
                 * page_size) // (1024 * 1024)
    except (OSError, subprocess.SubprocessError):
        pass
    return total, avail


def _cpu_ticks_darwin() -> tuple[int, int] | None:
    """macOS CPU 累计 tick：ctypes 调 host_statistics，返回 (total, idle)。

    macOS 没有 /proc/stat；用 Mach 的 HOST_CPU_LOAD_INFO 拿 4 个状态的
    累计 tick（user/system/idle/nice），两次采样差分即可算占用率。
    """
    try:
        import ctypes
        libc = ctypes.CDLL('/usr/lib/libSystem.dylib', use_errno=True)
        host_statistics = libc.host_statistics
        host_statistics.argtypes = [ctypes.c_uint, ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_int),
                                    ctypes.POINTER(ctypes.c_uint)]
        host_statistics.restype = ctypes.c_int
        ticks = (ctypes.c_int * 4)()
        count = ctypes.c_uint(4)
        # flavor 3 = HOST_CPU_LOAD_INFO
        if host_statistics(libc.mach_host_self(), 3, ticks,
                           ctypes.byref(count)) != 0:
            return None
        vals = [max(0, int(t)) for t in ticks]
    except (OSError, AttributeError, ValueError):
        return None
    return sum(vals), vals[2]          # idle 在下标 2


def _cpu_ticks() -> tuple[int, int] | None:
    """返回 (累计总 tick, 累计空闲 tick)。Linux 读 /proc/stat，macOS 走
    host_statistics；读不到返回 None。"""
    if sys.platform == 'darwin':
        return _cpu_ticks_darwin()
    try:
        with open('/proc/stat', encoding='ascii') as f:
            vals = [int(x) for x in f.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    if len(vals) < 4:
        return None
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)   # idle+iowait
    return sum(vals), idle


def _read_meminfo() -> tuple[int, int]:
    """返回 (总内存 MB, 可用内存 MB)。Linux 读 /proc/meminfo，macOS 走
    sysctl/vm_stat；读不到返回 0。"""
    if sys.platform == 'darwin':
        return _read_meminfo_darwin()
    total = avail = 0
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemTotal:'):
                    total = int(line.split()[1]) // 1024
                elif line.startswith('MemAvailable:'):
                    avail = int(line.split()[1]) // 1024
                if total and avail:
                    break
    except OSError:
        pass
    return total, avail


def _detect_gpus() -> list[GPUInfo]:
    """通过 nvidia-smi 探测 GPU；没有 nvidia-smi 或失败时返回空列表。"""
    if not shutil.which('nvidia-smi'):
        return []
    try:
        r = subprocess.run(
            ['nvidia-smi',
             '--query-gpu=name,memory.total,memory.free,memory.used',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=3)
        if r.returncode != 0:
            return []
        out = []
        for line in r.stdout.splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) < 4:
                continue
            try:
                out.append(GPUInfo(
                    name=parts[0],
                    total_mb=int(float(parts[1])),
                    free_mb=int(float(parts[2])),
                    used_mb=int(float(parts[3])),
                ))
            except ValueError:
                continue
        return out
    except (OSError, subprocess.SubprocessError):
        return []


def detect_hardware() -> HardwareProfile:
    """探测当前机器；任何子探测失败都不应阻止助手启动。"""
    total, avail = _read_meminfo()
    return HardwareProfile(
        cpu_cores=os.cpu_count() or 1,
        ram_total_mb=total,
        ram_available_mb=avail,
        gpus=_detect_gpus(),
        platform=os.uname().sysname if hasattr(os, 'uname') else '',
    )


def _pick_cuda_device(hw: HardwareProfile) -> str:
    """多卡时选空闲显存最多的卡，避免和 TTS 抢同一张。"""
    if not hw.gpus:
        return 'cpu'
    if len(hw.gpus) == 1:
        return 'cuda'
    idx = max(range(len(hw.gpus)), key=lambda i: hw.gpus[i].free_mb)
    return 'cuda:%d' % idx


def recommend(hw: HardwareProfile, priority: str = 'latency') -> Tuning:
    """根据硬件给出参数建议。

    原则：
      - 显存/内存越紧，分段越短、预取越少，避免 OOM 和长尾延迟；
      - 有足够空闲显存时把 ASR 放到 GPU（多卡时避开 TTS 所在卡）；
      - TTS 默认优先低延迟（CosyVoice 流式/短段），需要音色质量时
        可把 priority 设为 quality。
    """
    cores = max(1, hw.cpu_cores)
    free = hw.gpu_free_mb
    avail = hw.ram_available_mb
    gpu_dev = _pick_cuda_device(hw)

    if free >= 6000 and cores >= 8:
        tuning = Tuning(
            seg_chars=18, prefetch=3, max_q=12, frame_ms=20,
            asr_device=gpu_dev, tts_priority=priority,
            reason='显存充足：GPU ASR + 3 段预取')
    elif free >= 3000:
        tuning = Tuning(
            seg_chars=16, prefetch=2, max_q=8, frame_ms=20,
            asr_device=gpu_dev, tts_priority=priority,
            reason='显存够用：GPU ASR + 2 段预取')
    elif free >= 1200 and cores >= 4:
        tuning = Tuning(
            seg_chars=14, prefetch=2, max_q=6, frame_ms=20,
            asr_device='cpu', tts_priority=priority,
            reason='显存偏紧：ASR 留 CPU，缩短分段')
    else:
        tuning = Tuning(
            seg_chars=12, prefetch=1, max_q=4, frame_ms=30,
            asr_device='cpu', tts_priority='latency',
            reason='无可用显存：最小缓冲，保证不 OOM')

    # 内存很小的时候进一步收紧预取（预取会同时保留多段音频/文本）
    if avail and avail < 1500:
        tuning.prefetch = 1
        tuning.max_q = min(tuning.max_q, 4)
        tuning.reason += '；可用内存偏低，预取降到 1'

    return tuning


def apply_autotune(cfg, hw: HardwareProfile | None = None,
                   tuning: Tuning | None = None) -> Tuning:
    """把建议写回 Config；显式设置的环境变量优先，不被覆盖。

    返回实际使用的 Tuning，便于启动日志和 WebUI 展示。
    """
    from .config import _env_set   # 延迟导入，避免 config <-> hardware 循环

    hw = hw or detect_hardware()
    tuning = tuning or recommend(hw, priority=getattr(cfg.tts, 'priority', 'latency'))

    if not _env_set('SEG_CHARS'):
        cfg.seg.seg_chars = tuning.seg_chars
    if not _env_set('PREFETCH'):
        cfg.seg.prefetch = tuning.prefetch
    if not _env_set('TTS_MAX_Q'):
        cfg.tts.max_q = tuning.max_q
    if not _env_set('FRAME_MS'):
        cfg.audio.frame_ms = tuning.frame_ms
    if not _env_set('ASR_DEVICE'):
        cfg.asr.device = tuning.asr_device
    if not _env_set('TTS_PRIORITY'):
        cfg.tts.priority = tuning.tts_priority

    cfg.runtime.hardware = hw.to_dict()
    cfg.runtime.tuning = tuning.to_dict()
    return tuning


class SystemSampler:
    """实时系统采样，供 WebUI 监控页轮询。纯标准库，不引 psutil。

    - CPU：累计 tick 两次采样差分（Linux 读 /proc/stat，macOS 走
      host_statistics；首次调用返回 0，第二次起为真实占用）
    - 内存：/proc/meminfo（macOS 走 sysctl/vm_stat）
    - GPU：nvidia-smi，节流缓存（默认 3 秒内复用上次结果，避免高频 fork）
    """

    def __init__(self, gpu_interval: float = 3.0):
        self._gpu_interval = gpu_interval
        self._last_cpu: tuple[int, int] | None = None
        self._last_gpu_ts = 0.0
        self._last_gpus: list[dict[str, Any]] = []

    def sample(self) -> dict[str, Any]:
        return {'cpu_pct': self._cpu_pct(),
                'mem': self._mem(),
                'gpus': self._gpus()}

    def _cpu_pct(self) -> float:
        cur = _cpu_ticks()
        if cur is None:
            return 0.0
        total, idle = cur
        if self._last_cpu is None:
            self._last_cpu = cur
            return 0.0
        dt = total - self._last_cpu[0]
        di = idle - self._last_cpu[1]
        self._last_cpu = cur
        if dt <= 0:
            return 0.0
        return round(max(0.0, min(100.0, 100.0 * (1.0 - di / dt))), 1)

    def _mem(self) -> dict[str, Any]:
        if sys.platform == 'darwin':
            total, avail = _read_meminfo_darwin()
            used = max(0, total - avail)
            return {'total_mb': total, 'used_mb': used,
                    'pct': round(100.0 * used / total, 1) if total else 0.0}
        try:
            info: dict[str, int] = {}
            with open('/proc/meminfo', encoding='ascii') as f:
                for line in f:
                    key, _, rest = line.partition(':')
                    parts = rest.split()
                    if parts:
                        info[key.strip()] = int(parts[0])   # kB
        except (OSError, ValueError):
            return {'total_mb': 0, 'used_mb': 0, 'pct': 0.0}
        total = info.get('MemTotal', 0)
        avail = info.get('MemAvailable', info.get('MemFree', 0))
        used = max(0, total - avail)
        return {'total_mb': total // 1024, 'used_mb': used // 1024,
                'pct': round(100.0 * used / total, 1) if total else 0.0}

    def _gpus(self) -> list[dict[str, Any]]:
        now = time.time()
        if now - self._last_gpu_ts < self._gpu_interval:
            return self._last_gpus
        self._last_gpu_ts = now
        if not shutil.which('nvidia-smi'):
            return self._last_gpus
        try:
            out = subprocess.run(
                ['nvidia-smi',
                 '--query-gpu=index,name,utilization.gpu,memory.used,'
                 'memory.total,temperature.gpu,power.draw,power.limit',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5).stdout
        except (subprocess.SubprocessError, OSError):
            return self._last_gpus        # 查询失败保留上次结果
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) < 5:
                continue
            try:
                g = {'index': int(parts[0]), 'name': parts[1],
                     'util_pct': float(parts[2]),
                     'used_mb': int(parts[3]),
                     'total_mb': int(parts[4])}
                # 温度/功耗是老驱动上可能缺的扩展字段，有就多给
                if len(parts) > 5 and parts[5]:
                    g['temp_c'] = float(parts[5])
                if len(parts) > 6 and parts[6]:
                    g['power_w'] = float(parts[6])
                if len(parts) > 7 and parts[7]:
                    g['power_limit_w'] = float(parts[7])
                gpus.append(g)
            except ValueError:
                continue
        if gpus:
            self._last_gpus = gpus
        return self._last_gpus
