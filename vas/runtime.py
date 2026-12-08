# -*- coding: utf-8 -*-
"""进程级运行时工具：单实例锁、日志、启动预加载。"""
from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, asdict
from logging.handlers import RotatingFileHandler
from typing import Callable


# ─────────────────────────── 单实例 ───────────────────────────

class SingleInstance:
    """基于 flock 的单实例锁。

    Linux 上 flock 随进程退出自动释放；锁文件里写 PID，方便人工排查。
    """

    def __init__(self, path: str):
        self.path = os.path.expanduser(path)
        self._fh = None

    def acquire(self) -> bool:
        try:
            import fcntl
        except ImportError:      # 非 POSIX：退化为不限制
            return True
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            fh = open(self.path, 'a+')
        except OSError:
            return True
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(str(os.getpid()))
            fh.flush()
        except OSError:
            pass
        self._fh = fh
        return True

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except (ImportError, OSError):
            pass
        try:
            fh.close()
        except OSError:
            pass

    def __enter__(self):
        if not self.acquire():
            raise RuntimeError('已有语音助手实例在运行（锁文件 %s）' % self.path)
        return self

    def __exit__(self, *exc):
        self.release()


# ─────────────────────────── 日志 ───────────────────────────

class _StreamToLogger:
    """把 print/第三方 stderr 写入 logging，避免 Tee 双写和日志无轮转。"""

    def __init__(self, logger: logging.Logger, level: int):
        self.logger = logger
        self.level = level
        self._buf = ''

    def write(self, data: str) -> int:
        if not data:
            return 0
        self._buf += data
        while '\n' in self._buf:
            line, self._buf = self._buf.split('\n', 1)
            if line.strip():
                self.logger.log(self.level, line)
        return len(data)

    def flush(self) -> None:
        if self._buf.strip():
            self.logger.log(self.level, self._buf)
        self._buf = ''

    def isatty(self) -> bool:
        return False


def setup_logging(log_path: str, debug: bool = False,
                  max_bytes: int = 5 * 1024 * 1024,
                  backups: int = 3) -> logging.Logger:
    """配置根日志：轮转文件 + 原始终端输出，并把 stdout/stderr 接进来。

    重复调用是幂等的（测试/多入口不会叠加 handler）。
    """
    root = logging.getLogger()
    if getattr(root, '_vas_configured', False):
        return logging.getLogger('vas')

    root.setLevel(logging.DEBUG if debug else logging.INFO)
    fmt = logging.Formatter(
        '%(asctime)s %(levelname).1s %(message)s', '%H:%M:%S')

    console = logging.StreamHandler(sys.__stdout__)
    console.setFormatter(fmt)
    root.addHandler(console)

    try:
        os.makedirs(os.path.dirname(os.path.expanduser(log_path)),
                    exist_ok=True)
        file_handler = RotatingFileHandler(
            os.path.expanduser(log_path), maxBytes=max_bytes,
            backupCount=backups, encoding='utf-8')
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError:
        pass

    root._vas_configured = True  # type: ignore[attr-defined]
    log = logging.getLogger('vas')
    sys.stdout = _StreamToLogger(log, logging.INFO)  # type: ignore[assignment]
    sys.stderr = _StreamToLogger(log, logging.ERROR)  # type: ignore[assignment]
    return log


# ─────────────────────────── 预加载 ───────────────────────────

@dataclass
class PreloadResult:
    name: str
    ok: bool
    ms: float
    detail: str = ''

    def to_dict(self) -> dict:
        return asdict(self)


def preload_models(steps: list[tuple[str, Callable[[], object]]]) -> list[PreloadResult]:
    """按顺序执行启动预加载；单项失败不阻止其他项，结果交给 WebUI 展示。"""
    log = logging.getLogger('vas')
    results: list[PreloadResult] = []
    for name, fn in steps:
        t0 = time.perf_counter()
        try:
            detail = fn()
            ok = True
            detail = '' if detail is None else str(detail)
        except Exception as e:  # noqa: BLE001
            ok = False
            detail = str(e)[:200]
            log.warning('预加载 %s 失败: %s', name, detail)
        ms = (time.perf_counter() - t0) * 1000
        results.append(PreloadResult(name, ok, round(ms, 1), detail))
        if ok:
            log.info('预加载 %s 完成（%.0fms）', name, ms)
    return results
