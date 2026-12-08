# -*- coding: utf-8 -*-
"""LLM 会话客户端抽象接口。

策略模式：上层只依赖 ChatClient，不关心背后是 OpenCode、直接调 API 还是别的。
新后端只要实现 send() 和 wait_reply() 即可接入。
"""
from __future__ import annotations

import abc
from typing import Iterator
from dataclasses import dataclass


@dataclass
class ReplyChunk:
    """回复片段。kind: 'ack'（确认语）或 'final'（最终结果）。"""
    kind: str
    text: str


class ChatClient(abc.ABC):
    """LLM 会话客户端接口。"""

    #: 后端名称
    name: str = 'abstract'

    @abc.abstractmethod
    def send(self, text: str) -> None:
        """发送用户消息。失败抛异常。"""
        raise NotImplementedError

    @abc.abstractmethod
    def wait_reply(self, since_ms: int, timeout: float = 300.0) -> Iterator[ReplyChunk]:
        """等待回复，逐块 yield。

        since_ms: 起始时间戳（毫秒），只取此时间之后的消息。
        timeout: 超时秒数。

        yield 顺序：先 ack（确认语，立刻播），再 final（完整结果）。
        """
        raise NotImplementedError

    def close(self) -> None:
        """可选释放资源。默认空实现。"""

    def health(self) -> dict:
        """健康信息。默认返回名称。"""
        return {'backend': self.name}


class EchoClient(ChatClient):
    """测试用：回显用户输入，不真正调 LLM。"""

    name = 'echo'

    def __init__(self):
        self._last = ''

    def send(self, text: str) -> None:
        self._last = text

    def wait_reply(self, since_ms: int, timeout: float = 300.0) -> Iterator[ReplyChunk]:
        yield ReplyChunk('ack', '好的，我收到了。')
        yield ReplyChunk('final', '你说的是：%s' % self._last)