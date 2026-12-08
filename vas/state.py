# -*- coding: utf-8 -*-
"""运行期状态：对话记录、延迟指标、模型/服务健康、系统事件。

WebUI 只读这个对象，不再自己去猜进程内部状态。持久化使用 JSONL，
按行追加，进程崩溃也不会丢掉之前的记录。
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, asdict, field
from typing import Any


def _default_history_path() -> str:
    base = os.environ.get('VAS_STATE_DIR', '~/.cache/vas')
    return os.path.expanduser(os.path.join(base, 'history.jsonl'))


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round((p / 100.0) * (len(values) - 1)))))
    return float(values[idx])


@dataclass
class TurnRecord:
    """一轮对话的记录。"""

    ts: float
    user: str = ''
    assistant: str = ''
    interrupted: bool = False
    error: str = ''
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['ts_iso'] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.ts))
        return d


class RuntimeState:
    """线程安全的运行状态容器。"""

    def __init__(self, path: str | None = None, max_items: int = 200,
                 load: bool = True):
        self.started_at = time.time()
        self._lock = threading.RLock()
        self._turns: deque[TurnRecord] = deque(maxlen=max_items)
        self._events: deque[dict[str, Any]] = deque(maxlen=max_items)
        self.models: dict[str, Any] = {}
        self.services: dict[str, Any] = {}
        self.path = _default_history_path() if path is None else path
        if load and self.path:
            self._load()

    # ── 写入 ──

    def record_turn(self, user: str, assistant: str = '',
                    interrupted: bool = False, error: str = '',
                    timings: dict[str, float] | None = None) -> TurnRecord:
        rec = TurnRecord(ts=time.time(), user=user, assistant=assistant,
                         interrupted=interrupted, error=error,
                         timings={k: round(float(v), 1)
                                  for k, v in (timings or {}).items()
                                  if v is not None})
        with self._lock:
            self._turns.append(rec)
            self._append_jsonl(rec.to_dict())
        return rec

    def add_event(self, text: str, level: str = 'info',
                  **extra: Any) -> None:
        ev = {'ts': time.time(), 'level': level, 'text': text, **extra}
        ev['ts_iso'] = time.strftime('%Y-%m-%d %H:%M:%S',
                                     time.localtime(ev['ts']))
        with self._lock:
            self._events.append(ev)

    def set_models(self, models: dict[str, Any]) -> None:
        with self._lock:
            self.models = dict(models)

    def set_services(self, services: dict[str, Any]) -> None:
        with self._lock:
            self.services = dict(services)

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()
            self._events.clear()
            if self.path:
                try:
                    os.unlink(self.path)
                except OSError:
                    pass

    # ── 读取 ──

    def recent_turns(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._turns)[-max(0, limit):]
        return [r.to_dict() for r in items]

    def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._events)[-max(0, limit):]
        return list(items)

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            turns = list(self._turns)
        keys = ('asr_ms', 'llm_first_ms', 'tts_first_ms', 'total_ms')
        summary: dict[str, Any] = {
            'turns': len(turns),
            'interrupts': sum(1 for t in turns if t.interrupted),
            'errors': sum(1 for t in turns if t.error),
        }
        for key in keys:
            vals = [t.timings[key] for t in turns if key in t.timings]
            summary[key] = {
                'avg': round(sum(vals) / len(vals), 1) if vals else 0.0,
                'p95': round(_percentile(vals, 95), 1) if vals else 0.0,
                'count': len(vals),
            }
        return summary

    def snapshot(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            models = dict(self.models)
            services = dict(self.services)
        return {
            'started_at': self.started_at,
            'uptime_sec': round(time.time() - self.started_at, 1),
            'models': models,
            'services': services,
            'metrics': self.metrics(),
            'turns': self.recent_turns(limit),
            'events': self.recent_events(limit),
        }

    # ── 持久化 ──

    def _append_jsonl(self, data: dict[str, Any]) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
        except OSError:
            pass

    def _load(self) -> None:
        try:
            with open(self.path, encoding='utf-8') as f:
                lines = f.readlines()[-self._turns.maxlen:]
        except OSError:
            return
        for line in lines:
            try:
                obj = json.loads(line)
                self._turns.append(TurnRecord(
                    ts=float(obj.get('ts') or time.time()),
                    user=str(obj.get('user') or ''),
                    assistant=str(obj.get('assistant') or ''),
                    interrupted=bool(obj.get('interrupted')),
                    error=str(obj.get('error') or ''),
                    timings={k: float(v) for k, v in
                             (obj.get('timings') or {}).items()},
                ))
            except (ValueError, TypeError):
                continue
