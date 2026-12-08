# -*- coding: utf-8 -*-
"""LLM 会话客户端模块：策略模式 + 适配器。

导出：
  ChatClient       抽象接口（所有后端实现这个）
  ReplyChunk       回复片段（ack / final）
  OpenCodeCLI      OpenCode CLI 适配器（通过 opencode-cli 调用 API）
  EchoClient       测试用回显客户端

用法：
  from vas.llm import OpenCodeCLI

  client = OpenCodeCLI(session='xxx', nothink=True)
  client.resolve_session()
  client.switch_nothink()
  client.send('你好')
  for chunk in client.wait_reply(since_ms):
      print(chunk.kind, chunk.text)
  client.restore_model()
"""
from .base import ChatClient, ReplyChunk, EchoClient
from .opencode import OpenCodeCLI, ReplyError

__all__ = [
    'ChatClient',
    'ReplyChunk',
    'OpenCodeCLI',
    'ReplyError',
    'EchoClient',
]