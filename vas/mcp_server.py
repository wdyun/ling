# -*- coding: utf-8 -*-
"""MCP 服务：只向 LLM 暴露一个语音输出工具。

  tts_speak(text, tone='')    把文本朗读出来

设计（简化后）：
  - LLM 只给出「要说的文字」和可选的「语气」，不关心怎么切、怎么排队、
    什么时候停。
  - 切分、并行合成、流式播放、打断全部由语音助手内部处理。
  - 语音打断：麦克风在主服务（vas auto）手里，本进程播放期间通过
    `vas.interrupt` 标志文件接收主服务的停播通知（命中返回 interrupted）。
  - 复用主流程同一套 `build_synthesizer` + `StreamingSpeaker`：
      * 原生流式后端（如 CosyVoiceLocal）：边合成边播，首块延迟最低；
      * 整段合成后端（Qwen3 / CosyVoice HTTP、Edge）：按标点切段后由
        多个 worker 并行合成，播放第 N 段时第 N+1 段已经准备好。
  - `tone` 是语气预留位：目前不传也不会报错，后续可映射到各后端的
    情绪/风格参数。

麦克风、ASR、唤醒、打断、音色管理、转写等能力都属于语音助手应用本身
（`vas auto` 与 WebUI），不在这里提供给 MCP 客户端。

启动：
  python -m vas.mcp_server                # stdio（MCP 客户端标准方式）
  python -m vas.mcp_server --http         # streamable-http，默认 127.0.0.1:8383
  python vas/mcp_server.py --http --port 9000
"""
from __future__ import annotations

import os
import sys
import threading

# 支持两种方式启动：-m vas.mcp_server 或直接跑脚本
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vas.config import Config, load_env_file
from vas import interrupt as ipc


# ─────────────────────────── 核心服务 ───────────────────────────

class TtsService:
    """最小语音服务：文本 → 声音。

    把文本交给 `StreamingSpeaker` 后阻塞到本轮播完。阻塞是有意为之：
    LLM 的这次工具调用结束，主流程才会继续收音，避免边播边录导致回声。
    """

    def __init__(self, cfg=None, synth=None, speaker=None):
        load_env_file()
        # 测试可同时注入 synth + speaker，此时无需加载完整配置
        if cfg is None and (synth is None or speaker is None):
            cfg = Config.load()
        self.cfg = cfg
        # 合成后端与主流程一致：按配置/硬件选择，支持多后端回退与流式
        if synth is None:
            from vas.tts import build_synthesizer
            synth = build_synthesizer(self.cfg)
        self.synth = synth

        if speaker is None:
            from vas.pipeline import StreamingSpeaker
            from vas.audio import resolve_backend, MiniaudioPlayer
            _ab = resolve_backend(getattr(self.cfg.audio, 'backend', 'auto'))
            speaker = StreamingSpeaker(
                self.synth, self.cfg.tts.player, max_q=self.cfg.tts.max_q,
                max_seg_q=max(2, self.cfg.seg.prefetch + 1),
                player=(MiniaudioPlayer() if _ab == 'miniaudio' else None))
        self.speaker = speaker

        self._lock = threading.Lock()      # 同一时刻只播一段（工具调用天然串行）
        self._closed = threading.Event()

    def close(self) -> None:
        self._closed.set()
        try:
            self.speaker.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.synth.close()
        except Exception:  # noqa: BLE001
            pass

    # ── 对外：说一段话 ──

    def speak(self, text: str = '', tone: str = '') -> dict:
        """朗读一段文本。切分/排队/播放由内部处理，调用方只等结果。

        播放期间监听主服务发来的打断请求（`vas.interrupt` 标志文件）：
        命中打断词时立即停播，返回 interrupted=True，LLM 不应重读。
        """
        text = (text or '').strip()
        if not text:
            return {'ok': False, 'error': 'text 不能为空'}
        if self._closed.is_set():
            return {'ok': False, 'error': '服务已关闭'}

        with self._lock:
            # 新的一段优先：清掉上一轮可能残留的合成/播放
            self.speaker.reset()
            # 告诉主服务"正在朗读"：它监听打断词后经标志文件通知本进程停播
            token = None
            try:
                token = ipc.mark_playing()
            except Exception as e:  # noqa: BLE001
                print('[打断监听] 播放标记写入失败（本次不可语音打断）: %s'
                      % str(e)[:80], file=sys.stderr)
            hit = threading.Event()
            done = threading.Event()
            if token is not None:
                threading.Thread(
                    target=self._watch_interrupt,
                    args=(token, hit, done), daemon=True).start()
            try:
                self.speaker.push(text)
                self.speaker.finish()
                ok = self.speaker.wait(timeout=self._timeout_for(text))
            finally:
                done.set()
                if token is not None:
                    try:
                        ipc.clear_playing(token)
                    except Exception:  # noqa: BLE001
                        pass
            if hit.is_set():
                # 用户用打断词停掉了播放：不算合成失败，也不要再重读
                return {'ok': False, 'interrupted': True,
                        'error': ('播放被用户打断（命中打断词）。'
                                  '不要重读或补读这段内容，等待用户新指令。')}
            if not ok:
                # 合成失败或等待超时：停止残余，保证下一次不受影响
                self.speaker.stop()
                return {'ok': False,
                        'error': '语音合成失败或播放超时'}
            return {'ok': True, 'tone': tone or '', 'chars': len(text)}

    def _watch_interrupt(self, token: dict, hit: threading.Event,
                         done: threading.Event) -> None:
        """播放期间轮询打断请求；命中立即终止播放。"""
        pid = os.getpid()
        since = float(token.get('ts') or 0)
        while not done.is_set() and not self._closed.is_set():
            try:
                found = ipc.consume_interrupt(pid, since)
            except Exception:  # noqa: BLE001
                found = False
            if found:
                hit.set()
                try:
                    self.speaker.stop()
                except Exception:  # noqa: BLE001
                    pass
                return
            done.wait(0.1)

    def stop(self) -> dict:
        """内部打断接口：清空队列并终止当前播放。

        不暴露给 LLM。由应用侧（如打断词检测、关闭服务）按需调用。
        """
        self.speaker.stop()
        return {'ok': True}

    @staticmethod
    def _timeout_for(text: str) -> float:
        """按文本长度估算播放上限，避免无限等待。"""
        # 中文 TTS 大约 4~5 字/秒，留足余量；上限 10 分钟
        return max(30.0, min(600.0, len(text) * 0.5 + 20.0))


# ─────────────────────────── MCP 工具注册 ───────────────────────────

from mcp.server.mcpserver import MCPServer

mcp = MCPServer(
    name='voice-assistant',
    title='语音助手',
    description='本地语音输出：文本 → 语音（自动切分与流式播放）',
    version='0.5.0',
)

svc = TtsService()


@mcp.tool(description='把文本朗读出来。只需传入要朗读的中文正文；'
                      '分句、排队、流式播放和打断由语音助手内部处理，'
                      '不需要 wait/stop 等参数。tone 为语气预留，可留空。'
                      '若返回 interrupted=True，表示用户用打断词停掉了播放，'
                      '不要重读或补读，等待用户新指令。')
def tts_speak(text: str = '', tone: str = '') -> dict:
    """合成并播放一段文本（内部自动切分与流式播放）。"""
    return svc.speak(text, tone)


# ─────────────────────────── 入口 ───────────────────────────

def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description='语音助手 MCP 服务（仅 TTS 输出）')
    ap.add_argument('--http', action='store_true',
                    help='用 streamable-http 传输（默认 stdio）')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8383)
    ap.add_argument('--webui', action='store_true',
                    help='同时启动管理页面（默认 127.0.0.1:8765）')
    ap.add_argument('--webui-port', type=int, default=8765)
    args = ap.parse_args(argv)
    webui = None
    try:
        if args.webui:
            try:
                import contextlib
                from vas.webui import start_webui
                with contextlib.redirect_stdout(sys.stderr):
                    webui = start_webui(svc.cfg, port=args.webui_port)
            except Exception as e:  # noqa: BLE001
                print('管理页面启动失败（不影响 MCP）: %s' % e,
                      file=sys.stderr)
        if args.http:
            print('🔌 MCP streamable-http: http://%s:%d/mcp'
                  % (args.host, args.port), file=sys.stderr)
            mcp.run(transport='streamable-http', host=args.host,
                    port=args.port)
        else:
            mcp.run(transport='stdio')
    finally:
        import contextlib
        with contextlib.redirect_stdout(sys.stderr):
            if webui is not None:
                try:
                    webui.stop()
                except Exception:  # noqa: BLE001
                    pass
            svc.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
