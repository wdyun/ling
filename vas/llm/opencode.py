# -*- coding: utf-8 -*-
"""OpenCode CLI 适配器：通过 opencode-cli 与 OpenCode 会话交互。

OpenCode 是本机跑的 LLM 服务，提供 HTTP API；opencode-cli 是命令行封装。
本适配器通过 CLI 调用 API，实现 ChatClient 接口。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Iterator
from urllib.parse import quote

from .base import ChatClient, ReplyChunk

# 语音助手的会话指针。不能每次启动都在目录里挑"最新会话"：
# 用户可能在同目录开着桌面编码会话，那样语音提问会发进别人的会话，
# 还会把对方模型切成 nothink 导致报错。
_SESSION_STATE = os.path.expanduser('~/.cache/vas/session')
_VOICE_TITLE_PREFIX = '语音会话'
# 每条语音消息开头的短标记。详细说明已放进 OpenCode 全局 instructions
# （~/.config/opencode/vas-instructions.md），消息里不必再重复。
_VOICE_MARKER = '【语音消息】'


class ReplyError(RuntimeError):
    """本轮回复失败（模型报错/请求被拒等），调用方应立即停止等待。"""


class OpenCodeCLI(ChatClient):
    """通过 opencode-cli 调用 OpenCode API。"""

    name = 'opencode-cli'

    def __init__(self, cli_bin: str = '', session: str = '', nothink: bool = True,
                 prompt_prefix: str = '', think_variant: str = 'default',
                 agent: str = '', voice_prefix: str | None = None):
        self.cli_bin = cli_bin or self._find_cli()
        self.session = session
        self.nothink = nothink
        self.prompt_prefix = prompt_prefix
        self.think_variant = think_variant or 'default'
        self.agent = agent
        # None=用默认【语音消息】；字符串=自定义前缀（空串=不带前缀）
        self.voice_prefix = _VOICE_MARKER if voice_prefix is None else voice_prefix
        self._orig_model = None
        self._prompt_sent = False   # 提示词只在会话首次发送时带
        self._svc_env_resolved = False
        self._svc_env: dict | None = None

    def _find_cli(self) -> str:
        """自动探测 opencode-cli。"""
        cands = glob.glob(os.path.expanduser(
            '~/.config/ai.opencode.desktop/cli/*/opencode-cli'))
        if sys.platform == 'darwin':
            # macOS 桌面版的 userData 在 Library 下（Linux 是 ~/.config）
            cands += glob.glob(os.path.expanduser(
                '~/Library/Application Support/ai.opencode.desktop/cli/*/opencode-cli'))
        if cands:
            return cands[0]
        which = shutil.which('opencode')
        if which:
            return which
        raise FileNotFoundError('未找到 opencode-cli，请设置 OPENCODE_CLI_BIN 环境变量')

    def _service_env(self) -> dict | None:
        """为 opencode CLI 子进程解析后台服务的环境。

        桌面版启动共享服务时会把 XDG_STATE_HOME 指到自己的数据目录，
        服务发现文件（opencode/service.json，含 url/pid/password）也写在那。
        普通终端里没有这些环境变量，CLI 找不到已运行的服务就会尝试自启，
        与桌面版的服务抢端口失败。这里按约定路径找 service.json，找到且
        服务进程存活时，注入对应的 XDG_STATE_HOME 与凭据；找不到返回
        None（沿用当前环境，保持既有行为）。
        """
        if self._svc_env_resolved:
            return self._svc_env
        self._svc_env_resolved = True
        homes = []
        xdg = os.environ.get('XDG_STATE_HOME')
        if xdg:
            homes.append(xdg)
        homes.append(os.path.join(os.path.expanduser('~'), '.local', 'state'))
        if sys.platform == 'darwin':
            homes.append(os.path.expanduser(
                '~/Library/Application Support/ai.opencode.desktop'))
        else:
            homes.append(os.path.expanduser('~/.config/ai.opencode.desktop'))
        for home in homes:
            try:
                with open(os.path.join(home, 'opencode', 'service.json')) as f:
                    info = json.load(f)
            except (OSError, ValueError):
                continue
            pid, url = info.get('pid'), info.get('url')
            if not pid or not url:
                continue
            try:
                os.kill(int(pid), 0)      # 服务进程还活着
            except (OSError, ValueError, TypeError):
                continue
            env = dict(os.environ)
            env['XDG_STATE_HOME'] = home
            if info.get('password'):
                env.setdefault('OPENCODE_SERVER_USERNAME', 'opencode')
                env.setdefault('OPENCODE_SERVER_PASSWORD', str(info['password']))
            self._svc_env = env
            return env
        self._svc_env = None
        return None

    def _api(self, verb: str, path: str, data: dict | None = None,
             timeout: float = 120):
        """调用 OpenCode API。timeout 可按调用方需要收紧（如轮询）。"""
        cmd = [self.cli_bin, 'api', verb, path]
        if data is not None:
            cmd += ['--data', json.dumps(data, ensure_ascii=False)]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, env=self._service_env())
        if r.returncode != 0:
            sys.stderr.write('[api错误] %s\n%s\n' % (path, r.stderr or r.stdout))
            return None
        out = r.stdout.strip()
        if not out:
            return {}
        try:
            obj = json.loads(out)
        except json.JSONDecodeError:
            return out
        if isinstance(obj, dict) and 'data' in obj:
            return obj['data']
        return obj

    @staticmethod
    def _read_state() -> str:
        try:
            with open(_SESSION_STATE) as f:
                return f.read().strip()
        except OSError:
            return ''

    @staticmethod
    def _write_state(sid: str) -> None:
        try:
            os.makedirs(os.path.dirname(_SESSION_STATE), exist_ok=True)
            with open(_SESSION_STATE, 'w') as f:
                f.write(sid)
        except OSError:
            pass

    def _session_ok(self, sid: str, directory: str) -> bool:
        """会话存在且属于当前目录。"""
        if not sid:
            return False
        s = self._api('get', '/api/session/%s' % sid)
        if not isinstance(s, dict) or not s.get('id'):
            return False
        d = (s.get('location') or {}).get('directory')
        return not d or os.path.realpath(d) == os.path.realpath(directory)

    def _session_exists(self, sid: str) -> bool:
        """会话存在即可，不校验目录（用户显式绑定的跨项目会话也应生效）。"""
        if not sid:
            return False
        s = self._api('get', '/api/session/%s' % sid)
        return isinstance(s, dict) and bool(s.get('id'))

    def list_projects(self) -> list[dict]:
        """列出 OpenCode 服务端已知的项目（供管理页面选择绑定项目）。"""
        data = self._api('get', '/api/project')
        if isinstance(data, dict):
            data = data.get('data') or []
        projects, seen = [], set()
        for p in (data or []):
            if not isinstance(p, dict):
                continue
            d = p.get('canonical') or p.get('worktree') or ''
            if not d or d in seen:
                continue
            seen.add(d)
            projects.append({'id': p.get('id') or '', 'directory': d})
        return projects

    # ── Agent / Session 管理（管理页面接入用）──

    def list_agents(self, directory: str = '') -> list[dict]:
        d = directory or os.getcwd()
        data = self._api('get', '/api/agent?location[directory]=%s'
                         % quote(d, safe=''))
        if isinstance(data, dict):
            data = data.get('data') or []
        return [a for a in (data or []) if isinstance(a, dict)]

    def list_sessions(self, limit: int = 30, directory: str = '',
                      search: str = '') -> list[dict]:
        d = directory or os.getcwd()
        qs = ('directory=%s&order=desc&limit=%d&parentID=null&archived=false'
              % (quote(d, safe=''), max(1, min(int(limit), 100))))
        if search:
            qs += '&search=%s' % quote(search, safe='')
        data = self._api('get', '/api/session?%s' % qs)
        return [s for s in (data or []) if isinstance(s, dict)]

    def switch_agent(self, session: str, agent: str) -> bool:
        if not session or not agent:
            return False
        return self._api(
            'post', '/api/session/%s/agent' % session,
            {'agent': agent}) is not None

    def get_session(self, sid: str) -> dict | None:
        """读取单个会话详情（绑定其他项目的会话时用来展示信息）。"""
        if not sid:
            return None
        s = self._api('get', '/api/session/%s' % sid)
        return s if isinstance(s, dict) and s.get('id') else None

    def create_session(self, agent: str = '', title: str = '',
                       directory: str = '') -> dict | None:
        d = directory or os.getcwd()
        body = {
            'location': {'directory': d},
            'title': title or ('语音会话 ' + time.strftime('%Y-%m-%d %H:%M')),
        }
        if agent:
            body['agent'] = agent
        data = self._api('post', '/api/session', body)
        return data if isinstance(data, dict) and data.get('id') else None

    def resolve_session(self) -> None:
        """确定语音会话：显式绑定 → 记住的语音会话 → 本目录语音会话 → 新建。

        显式绑定的会话（可能是其他项目的）只要存在就直接使用；
        自动挑选的路径仍限定当前目录，且绝不能在目录里直接挑最新会话：
        同目录下可能有用户正在用的桌面编码会话，语音提问会发错地方。
        """
        directory = os.getcwd()
        if self.session:
            if self._session_exists(self.session):
                self._prompt_sent = False   # 切换到指定会话，首次要带提示词
                return
            sys.stderr.write('⚠️ 指定的会话不存在，改为自动选择\n')
            self.session = ''

        try:
            sid = self._read_state()
            if self._session_ok(sid, directory):
                self.session = sid
                print('🔗 使用上次的语音会话: %s' % sid)
                self._prompt_sent = False
                return

            qs = ('directory=%s&order=desc&limit=20'
                  '&parentID=null&archived=false' % quote(directory, safe=''))
            data = self._api('get', '/api/session?%s' % qs)
            if isinstance(data, list):
                for s in data:
                    if not isinstance(s, dict) or not s.get('id'):
                        continue
                    title = s.get('title') or ''
                    if title.startswith(_VOICE_TITLE_PREFIX):
                        self.session = s['id']
                        self._write_state(self.session)
                        print('🔗 使用语音会话: %s' % self.session)
                        return

            body = {
                'location': {'directory': directory},
                'title': _VOICE_TITLE_PREFIX + ' '
                         + time.strftime('%Y-%m-%d %H:%M'),
            }
            if self.agent:
                body['agent'] = self.agent
            data = self._api('post', '/api/session', body)
            if isinstance(data, dict) and data.get('id'):
                self.session = data['id']
                self._write_state(self.session)
                print('✨ 已新建语音会话: %s' % self.session)
                return
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[会话解析失败] %s\n' % e)
        raise RuntimeError('无法确定会话（OpenCode 服务不可用？）')

    def send(self, text: str) -> None:
        """发送用户消息。

        【语音消息】标记每条都带，让模型始终知道这是语音转写；
        prompt_prefix 仅在未配置自定义 agent 时于会话首次发送时带
        （配置了 agent 时系统提示词由 agent 文件承载并热同步）。
        """
        if not self.session:
            self.resolve_session()
        prefix = self.voice_prefix
        # 自定义 agent（如 voice）自带系统提示词，prefix 不再重复发送；
        # 设置页改提示词会经 _sync_voice_agent 同步进 agent 文件生效
        if not self._prompt_sent and self.prompt_prefix and not self.agent:
            prefix += self.prompt_prefix
        body = {'text': prefix + text}
        r = self._api('post', '/api/session/%s/prompt' % self.session, body)
        if r is None:
            raise RuntimeError('prompt 发送失败')
        # 只有发送成功才标记，避免一次失败后整轮会话都丢了详细说明
        self._prompt_sent = True

    def _session_model(self) -> dict | None:
        """读取会话当前模型引用；新会话还没绑定模型时用服务器默认模型。"""
        if not self.session:
            return None
        s = self._api('get', '/api/session/%s' % self.session)
        m = s.get('model') if isinstance(s, dict) else None
        if isinstance(m, dict) and m.get('id'):
            return m
        directory = ''
        if isinstance(s, dict):
            directory = (s.get('location') or {}).get('directory') or ''
        directory = directory or os.getcwd()
        info = self._api('get', '/api/model/default?location[directory]=%s'
                         % quote(directory, safe=''))
        if isinstance(info, dict) and info.get('id'):
            return {
                'id': info.get('modelID') or info['id'],
                'providerID': info.get('providerID') or 'strata',
            }
        return None

    def _model_variants(self, model_id: str,
                        provider: str = '') -> list[str] | None:
        """返回模型可用变体；查不到时返回 None。"""
        data = self._api('get', '/api/model')
        if not isinstance(data, list):
            return None
        for m in data:
            if not isinstance(m, dict) or m.get('id') != model_id:
                continue
            if provider and m.get('providerID') not in (provider, None):
                continue
            return [v.get('id') for v in (m.get('variants') or [])
                    if isinstance(v, dict) and v.get('id')]
        return None

    def switch_nothink(self) -> None:
        """把会话切到 nothink，让第一句语音回应尽快出声。

        参考旧脚本：切换前记住"思考态"模型，收到确认语后立刻切回。
        注意不能简单沿用当前 variant —— 若会话已被卡在 nothink，
        再保存 nothink 就永远回不到思考模型了。
        """
        if not self.nothink or not self.session:
            return
        try:
            m = self._session_model()
            if m is None:
                return
            # 有些模型（如 deepseek-flash）根本没有 nothink 变体。
            # 硬切会让后端在下一轮直接报错，所以先确认再切。
            variants = self._model_variants(m['id'], m.get('providerID') or '')
            if variants is not None and 'nothink' not in variants:
                print('🧠 该模型没有 nothink 变体，本轮按原模型回答')
                return
            # 当前若不是 nothink（比如用户选了 high），保留它作为干活态；
            # 若已经被卡在 nothink，则回到配置的思考变体。
            think = m.get('variant') or self.think_variant
            if think == 'nothink':
                think = self.think_variant
            self._orig_model = {
                'id': m['id'],
                'providerID': m.get('providerID') or 'strata',
                'variant': think,
            }
            ref = dict(self._orig_model)
            ref['variant'] = 'nothink'
            # _api 成功但无输出时返回 {}，不能用真值判断，否则会误判失败、
            # 丢掉 _orig_model，导致回复后无法恢复原模型。
            ok = self._api('post', '/api/session/%s/model' % self.session, {'model': ref})
            if ok is not None:
                print('🧠 语音回答：已切到 nothink（低延迟）')
            else:
                self._orig_model = None
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[nothink 切换失败] %s\n' % str(e)[:120])
            self._orig_model = None

    def restore_model(self) -> None:
        """切回思考模型，供后续工具调用/任务执行使用。幂等。"""
        if not self._orig_model or not self.session:
            return
        try:
            self._api('post', '/api/session/%s/model' % self.session,
                      {'model': self._orig_model})
            print('🧠 干活模式：已切回思考模型')
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._orig_model = None

    def ensure_thinking(self) -> None:
        """启动时纠正被历史 bug 卡在 nothink 的会话。"""
        if not self.nothink or not self.session:
            return
        try:
            m = self._session_model()
            if m is None:
                return
            if (m.get('variant') or 'default') != 'nothink':
                return
            ref = {
                'id': m['id'],
                'providerID': m.get('providerID') or 'strata',
                'variant': self.think_variant,
            }
            if self._api('post', '/api/session/%s/model' % self.session,
                         {'model': ref}) is not None:
                print('🧠 会话曾停留在 nothink，已恢复思考模型')
        except Exception as e:  # noqa: BLE001
            sys.stderr.write('[思考模型恢复失败] %s\n' % str(e)[:120])

    def wait_reply_deltas(self, since_ms: int, timeout: float = 300.0,
                          cancel=None) -> Iterator[ReplyChunk]:
        """流式取回复：模型每吐一点文本就 yield 增量（kind='delta'）。

        与 wait_reply 的区别：不等"ack + final"两段，而是把累计文本的
        增量持续推出去，配合 StreamingSpeaker 实现"边想边说"。
        会话空闲后做最后一次补取然后结束。

        cancel: 可选回调；返回 True 时尽快退出（用于打断/退出）。
        """
        sent = ''
        got_any = False
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cancel is not None and cancel():
                return
            try:
                r = self._fetch_reply(since_ms, timeout=15)
            except Exception as e:  # noqa: BLE001
                yield ReplyChunk('error', '这轮出错了：%s' % str(e)[:150])
                return
            if r and r != sent:
                delta = r[len(sent):] if r.startswith(sent) else r
                if delta:
                    sent = r
                    got_any = True
                    yield ReplyChunk('delta', delta)
            # 空闲判定：拿到过内容后调 wait API，空闲则补取一次收尾
            if got_any:
                if cancel is not None and cancel():
                    return
                try:
                    idle = self._api(
                        'post', '/api/experimental/session/%s/wait' % self.session,
                        timeout=15)
                    if idle is not None:
                        time.sleep(0.3)
                        r2 = self._fetch_reply(since_ms, timeout=15)
                        if r2 and r2 != sent:
                            delta = r2[len(sent):] if r2.startswith(sent) else r2
                            if delta:
                                yield ReplyChunk('delta', delta)
                        return
                except Exception:  # noqa: BLE001
                    pass
            # 0.1s 轮询：尽快拿到第一句确认语，好立刻切回思考模型
            time.sleep(0.1)
        yield ReplyChunk('error', '这轮等太久了，先结束。')

    def wait_reply(self, since_ms: int, timeout: float = 300.0) -> Iterator[ReplyChunk]:
        """等待回复，逐块 yield。

        两阶段：
          1) 快速拿到第一条文本（ack，确认语）
          2) 等最终结果（final）
        """
        ack = None
        t0 = time.time()

        # 阶段1：等第一条文本
        while time.time() - t0 < timeout:
            try:
                r = self._fetch_reply(since_ms)
            except Exception as e:  # noqa: BLE001
                yield ReplyChunk('final', '这轮出错了：%s' % str(e)[:150])
                return
            if r:
                ack = r
                yield ReplyChunk('ack', ack)
                break
            time.sleep(0.1)
        if ack is None:
            return

        # 阶段2：等最终结果
        t1 = time.time()
        while time.time() - t1 < timeout:
            try:
                r = self._fetch_reply(since_ms)
            except Exception as e:  # noqa: BLE001
                yield ReplyChunk('final', '这轮出错了：%s' % str(e)[:150])
                return
            if r and r != ack:
                remainder = r[len(ack):].lstrip('\n') if r.startswith(ack) else r
                if remainder:
                    yield ReplyChunk('final', remainder)
                return
            try:
                idle = self._api('post', '/api/experimental/session/%s/wait' % self.session)
                if idle is not None:
                    time.sleep(0.2)
                    r2 = self._fetch_reply(since_ms)
                    if r2 and r2 != ack:
                        remainder = r2[len(ack):].lstrip('\n') if r2.startswith(ack) else r2
                        if remainder:
                            yield ReplyChunk('final', remainder)
                    return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.2)

    def _fetch_reply(self, since_ms: int, timeout: float = 120) -> str | None:
        """取 since_ms 之后的所有助手文本（按时间拼接）。"""
        if not self.session:
            return None
        data = self._api('get', '/api/session/%s/message' % self.session,
                         timeout=timeout)
        if not isinstance(data, list):
            return None
        texts = []
        for msg in data:
            if not isinstance(msg, dict):
                continue
            info = msg.get('info') or msg
            t = msg.get('time') or info.get('time') or {}
            created = t.get('created') if isinstance(t, dict) else None
            if created is None or created < since_ms:
                continue
            rtype = msg.get('type') or info.get('type') or info.get('role')
            if rtype == 'assistant' and (msg.get('finish') == 'error' or info.get('error')):
                # 本轮窗口内的失败消息：立刻抛出，避免空等到超时
                err = info.get('error') or {}
                if isinstance(err, dict):
                    detail = err.get('message') or json.dumps(err, ensure_ascii=False)[:200]
                else:
                    detail = str(err)[:200]
                raise ReplyError(detail)
            if rtype != 'assistant':
                continue
            parts = (msg.get('parts') or msg.get('content')
                     or info.get('parts') or info.get('content') or [])
            msg_texts = [p.get('text', '') for p in parts
                         if isinstance(p, dict) and p.get('type') == 'text']
            text = '\n'.join(x for x in msg_texts if x).strip()
            if text:
                texts.append((created, text))
        texts.sort(key=lambda x: x[0])
        all_text = '\n'.join(t for _, t in texts).strip()
        return all_text if all_text else None

    def health(self) -> dict:
        return {
            'backend': self.name,
            'cli_bin': self.cli_bin,
            'session': self.session,
            'exists': os.path.isfile(self.cli_bin),
            'service_discovered': self._service_env() is not None,
        }