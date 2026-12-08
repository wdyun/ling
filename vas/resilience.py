# -*- coding: utf-8 -*-
"""轻量熔断器：避免某个后端挂掉后，每一段文本都重新等一次超时。

场景：Qwen3-TTS 服务没启动时，旧逻辑每合成一段都要先吃一次
connection refused，再回退 EdgeTTS，既慢又刷日志。熔断器在第一次
失败后把该后端短路一段时间，到期再放一个请求探活。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class CircuitBreaker:
    """单后端的熔断状态。

    failure_threshold=1 表示失败一次就打开；语音链路对延迟敏感，
    没必要连续重试。cooldown_sec 到期后进入半开：允许一次试探，
    成功则关闭，失败则重新计时。
    """

    name: str = ''
    failure_threshold: int = 1
    cooldown_sec: float = 30.0
    clock: object = time.monotonic
    _failures: int = field(default=0, init=False)
    _open_until: float = field(default=0.0, init=False)
    _last_error: str = field(default='', init=False)

    def allow(self) -> bool:
        return self.clock() >= self._open_until

    def success(self) -> None:
        self._failures = 0
        self._open_until = 0.0
        self._last_error = ''

    def failure(self, error: str = '') -> None:
        self._failures += 1
        self._last_error = error[:160]
        if self._failures >= self.failure_threshold:
            self._open_until = self.clock() + self.cooldown_sec

    @property
    def is_open(self) -> bool:
        return not self.allow()

    def state(self) -> dict:
        return {
            'name': self.name,
            'open': self.is_open,
            'failures': self._failures,
            'retry_in_sec': max(0.0, round(self._open_until - self.clock(), 1)),
            'last_error': self._last_error,
        }
