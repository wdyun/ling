# -*- coding: utf-8 -*-
"""命令行入口：vas <子命令>。

子命令：
  health          检查各后端健康状态（TTS/ASR/KWS/LLM）
  doctor          硬件、配置、模型路径、服务状态一览
  say <文本>      仅 TTS 播报
  bench-tts       对比 stream=True/False 的首块延迟
  auto            自动模式（唤醒 → 录音 → LLM → 播报）
"""
from __future__ import annotations

import os
import sys
import time


def cmd_health() -> int:
    from .bootstrap import build_asr
    from .config import Config
    from .tts import build_synthesizer
    from .wake import SherpaKWS

    cfg = Config.load()
    print('== 配置 ==')
    print('  TTS  backend=%s priority=%s order=%s'
          % (cfg.tts.backend, cfg.tts.priority,
             ' → '.join(cfg.runtime.tts_order)))
    print('  ASR  backend=%s device=%s' % (cfg.asr.backend, cfg.asr.device))
    print('  WAKE backend=%s words=%s'
          % (cfg.wake.backend, ','.join(cfg.wake.wake_words[:3])))
    print('  LLM  backend=%s cli=%s'
          % (cfg.llm.backend, cfg.llm.cli_bin or '(自动探测)'))
    print('  硬件 %s' % (cfg.runtime.hardware or '(未探测)'))

    print('\n== TTS 健康 ==')
    synth = build_synthesizer(cfg)
    for item in synth.health().get('backends', []):
        print(' ', item)
    print('\n== ASR 健康 ==')
    print(' ', build_asr(cfg).health())
    print('\n== KWS 健康 ==')
    print(' ', SherpaKWS(cfg.wake.kws_dir, cfg.wake.wake_words).health())
    return 0


def cmd_doctor() -> int:
    """部署排障：不加载模型，只打印配置/硬件/路径/服务探测结果。"""
    from .bootstrap import build_asr
    from .config import Config
    from .tts import build_synthesizer

    cfg = Config.load()
    print('== 硬件 ==')
    hw = cfg.runtime.hardware or {}
    print('  CPU 核心:', hw.get('cpu_cores'))
    print('  内存 MB :', hw.get('ram_total_mb'), '可用', hw.get('ram_available_mb'))
    for g in hw.get('gpus') or []:
        print('  GPU     : %s  %d/%d MB 空闲'
              % (g.get('name'), g.get('free_mb', 0), g.get('total_mb', 0)))
    print('== 自动调参 ==')
    print(' ', cfg.runtime.tuning or '(关闭)')
    print('== 模型路径 ==')
    print('  SenseVoice:', cfg.asr.sensevoice_model)
    print('  Whisper   :', cfg.asr.whisper_model)
    print('  KWS       :', cfg.wake.kws_dir)
    print('  TTS 模型  :', cfg.tts.model_dir)
    print('== 服务 ==')
    print('  Qwen3    :', cfg.tts.qwen3_url)
    print('  CosyVoice:', cfg.tts.url)
    try:
        synth = build_synthesizer(cfg)
        print('  TTS 探测 :', synth.health())
    except Exception as e:  # noqa: BLE001
        print('  TTS 探测失败:', e)
    try:
        print('  ASR 描述 :', build_asr(cfg).health())
    except Exception as e:  # noqa: BLE001
        print('  ASR 描述失败:', e)
    print('== 配置文件 ==')
    from .config_store import config_path
    print(' ', config_path())
    return 0


def cmd_say(text: str) -> int:
    from .audio import make_player
    from .config import Config
    from .tts import build_synthesizer

    cfg = Config.load()
    synth = build_synthesizer(cfg)
    player = make_player(cfg.audio.backend, cfg.tts.player)
    played = False
    for clip in synth.stream(text):
        try:
            if player.play(clip):
                played = True
        finally:
            clip.cleanup()   # 删除 edge-tts 等落盘的临时音频
    if not played:
        print('语音合成失败：所有后端都没有出声')
        return 1
    return 0


def cmd_bench_tts() -> int:
    """对比流式 vs 整段的首字节延迟。"""
    from .config import Config
    from .tts import CosyVoiceLocal

    cfg = Config.load()
    text = ('今天主要改了语音脚本的分段逻辑，以前是按句号硬切，段落太碎，'
            '本地合成跟不上播放速度就会卡顿。现在改成贪心累积。')
    synth = CosyVoiceLocal(cfg.tts.model_dir, cfg.tts.speaker)
    print('== stream=False ==')
    t0 = time.time()
    clip = synth.synthesize(text)
    elapsed = time.time() - t0
    if clip is None:
        print('  整段合成失败')
    else:
        print('  整段合成 %.2fs（音频 %.1fs）' % (elapsed, clip.duration))
        clip.cleanup()
    print('== stream=True ==')
    t0 = time.time()
    n = 0
    for clip in synth.stream(text):
        if n == 0:
            print('  首块 %.2fs' % (time.time() - t0))
        n += 1
        clip.cleanup()
    print('  共 %d 块，总耗时 %.1fs' % (n, time.time() - t0))
    return 0


def cmd_auto() -> int:
    """语音输入主循环（唤醒 → VAD 切句 → ASR → LLM）。

    职责边界：本进程只管"听"和"管"——收音、唤醒、识别、把文字送进
    OpenCode 会话、监听打断词（通过标志文件通知 MCP 播放进程停播）、
    WebUI。朗读输出一律由 LLM 调 MCP 的 tts_speak 完成，本进程不再
    直接合成/播报 LLM 回复（仅在唤醒应答、退出问候、报错时本地出声）。

    其他既有特性：
      - 启动时预加载所有模型，不把首次对话当冷启动；
      - 单实例锁 + 轮转日志 + 运行状态供 WebUI 读取。
    """
    import signal
    import tempfile
    import threading
    import wave

    from .audio import (MicrophoneStream, VAD, UtteranceBuffer,
                        silence_if_quiet, make_mic, resolve_backend,
                        MiniaudioPlayer)
    from .bootstrap import build_asr, build_llm, preload_all
    from .config import Config
    from .pipeline import StreamingSpeaker
    from .runtime import SingleInstance, setup_logging
    from .state import RuntimeState
    from .tts import build_synthesizer
    from .wake import SherpaKWS, WakeMatcher
    from .webui import start_webui

    cfg = Config.load()
    log_path = os.environ.get(
        'VAS_LOG_FILE',
        os.path.join(os.path.dirname(os.path.dirname(__file__)),
                     'vas-auto.log'))
    log = setup_logging(log_path, cfg.debug,
                        cfg.runtime.log_max_bytes, cfg.runtime.log_backups)

    lock = SingleInstance('~/.cache/vas/assistant.lock')
    if not lock.acquire():
        log.error('已有语音助手实例在运行，退出。锁文件：%s',
                  os.path.expanduser('~/.cache/vas/assistant.lock'))
        return 1

    state = RuntimeState()
    state.add_event('进程启动', level='info', pid=os.getpid())
    webui = None
    speaker = None
    synth = None
    mic = None
    try:
        # ── 组装各层 ──
        synth = build_synthesizer(cfg)
        asr = build_asr(cfg)
        llm = build_llm(cfg)

        mic = make_mic(cfg.audio.backend, cfg.audio.sample_rate,
                       cfg.audio.device, cfg.audio.frame_ms)
        vad = VAD(cfg.audio.sample_rate, rms_gate=cfg.audio.onset_rms)
        buf = UtteranceBuffer(
            cfg.audio.silence_sec, cfg.audio.frame_ms,
            max_frames=int(cfg.audio.max_utterance_sec * 1000
                           / cfg.audio.frame_ms),
            onset_frames=cfg.audio.onset_frames)
        matcher = WakeMatcher(cfg.wake.wake_words)

        # ── 唤醒 / 打断 KWS：都在启动时加载，避免播报中临时加载卡顿 ──
        kws = None
        if cfg.wake.backend == 'kws':
            try:
                kws = SherpaKWS(cfg.wake.kws_dir, cfg.wake.wake_words,
                                cfg.audio.sample_rate)
                # WebUI/配置里改的唤醒词要真正生效，而不是只用模型自带词表
                try:
                    kws.set_custom_keywords(cfg.wake.wake_words)
                except Exception as e:  # noqa: BLE001
                    log.warning('自定义唤醒词未生效: %s', str(e)[:100])
            except Exception as e:  # noqa: BLE001
                log.warning('KWS 不可用，回退 VAD+ASR 唤醒: %s', str(e)[:100])
                kws = None
        barge = None
        if kws is not None and cfg.wake.barge_words:
            try:
                # 打断检测比唤醒更保守：threshold 调高（更难触发）、
                # boost 调低，防止视频台词里的常用词误打断；
                # 真人贴着麦克风说打断词，置信度远高于此线。
                barge = SherpaKWS(
                    cfg.wake.kws_dir, cfg.wake.barge_words,
                    cfg.audio.sample_rate,
                    keywords_threshold=0.55, keywords_score=1.0)
                barge.set_custom_keywords(cfg.wake.barge_words)
            except Exception as e:  # noqa: BLE001
                log.warning('打断检测不可用: %s', str(e)[:100])
                barge = None

        # ── 启动预加载：模型一次加载，后续不卸载 ──
        report = preload_all(cfg, synth, asr, kws, barge, llm, state)
        for item in report:
            if not item['ok']:
                log.warning('预加载未完成：%s（%s）',
                            item['name'], item.get('detail'))
        state.set_services({
            'tts': synth.health(),
            'asr': asr.health(),
            'wake': kws.health() if kws else {},
            'barge': barge.health() if barge else {},
        })

        _audio_backend = resolve_backend(cfg.audio.backend)
        speaker = StreamingSpeaker(
            synth, cfg.tts.player, max_q=cfg.tts.max_q,
            max_seg_q=max(2, cfg.seg.prefetch + 1),
            player=(MiniaudioPlayer() if _audio_backend == 'miniaudio'
                    else None))

        # ── 常驻打断监听：只要 MCP 在朗读就盯着打断词 ──
        # 旧实现把监听线程绑在 LLM 轮次上，轮次一结束就拆掉；但朗读
        # 在独立 MCP 进程里异步继续，导致"播到一半想打断"没人听。
        # 现在改成常驻线程，与轮次生命周期解耦。
        def barge_watch():
            """播放期间监听打断词；命中后写打断请求让 MCP 停播。"""
            from . import interrupt as ipc
            last_token = None
            while not stop_event.is_set():
                tok = ipc.is_playing()
                if tok is None:
                    last_token = None
                    time.sleep(0.2)
                    continue
                if last_token is None or tok.get('pid') != last_token.get('pid'):
                    last_token = tok
                    mic.drain()          # 清掉积压的旧音频再开始监听
                    barge.reset()
                frame = mic.read_frame()
                if frame is None:
                    continue
                # 音量门限：低音量帧（视频外放、远处人声）换成静音再喂，
                # 防止台词里的「停止/结束」误触发。每帧读配置，
                # WebUI 拖动门限线即刻生效。
                gate_rms = float(cfg.wake.barge_min_rms)
                if barge.detect(silence_if_quiet(frame, gate_rms)):
                    print('🛑 打断词命中，通知 MCP 停播')
                    try:
                        ipc.request_interrupt()
                    except Exception as e:  # noqa: BLE001
                        print('⚠️ 打断通知写入失败: %s' % str(e)[:80])
                    state.add_event('MCP 播放被用户打断', level='info')
                    barge_hit.set()          # 通知当前轮次（若在等 LLM）
                    time.sleep(0.5)      # 等播放进程真正停下再复位

        barge_thread = None   # stop_event 定义后再 start()
        # 打断命中信号：常驻监听线程置位，轮次代码读取后清除
        barge_hit = threading.Event()

        try:
            webui = start_webui(
                cfg, port=int(os.environ.get('VAS_WEBUI_PORT', '8765')),
                state=state, synth=synth, preload_report=report, llm=llm,
                mic=mic, vad=vad)
            webui.get_status()   # 先填充一次服务状态缓存
        except Exception as e:  # noqa: BLE001
            log.warning('WebUI 启动失败（不影响语音主流程）: %s', str(e)[:120])
            webui = None

        gpus = cfg.runtime.hardware.get('gpus') or []
        hw_desc = ('CPU %s 核' % cfg.runtime.hardware.get('cpu_cores', '?'))
        if gpus:
            hw_desc += ' · ' + ' / '.join(
                '%s %dMB 空闲' % (g.get('name'), g.get('free_mb', 0))
                for g in gpus)
        print('👂 语音服务（唤醒词: %s）' % '、'.join(cfg.wake.wake_words))
        print('   🔊 文字回复不自动朗读，由 LLM 调 tts_speak 决定（自动切分/流式播放）')
        print('   硬件: %s' % hw_desc)
        print('   调参: %s' % (cfg.runtime.tuning.get('reason') or '默认'))
        print('   说"退出"或 Ctrl+C 结束')

        stop_event = threading.Event()
        if barge is not None:
            barge_thread = threading.Thread(
                target=barge_watch, daemon=True, name='barge-watch')
            barge_thread.start()

        def _on_shutdown(signum, frame):
            log.info('收到信号 %s，准备退出', signum)
            stop_event.set()
            if speaker is not None:
                try:
                    speaker.stop()
                except Exception:  # noqa: BLE001
                    pass

        old_term = signal.signal(signal.SIGTERM, _on_shutdown)
        old_int = signal.signal(signal.SIGINT, _on_shutdown)

        awake = False
        awake_until = 0.0
        turn_start: float | None = None

        def speak(text: str) -> None:
            """推给流式播报管道并等播完；开头若是预录应答则先快速播放。"""
            payload = speaker.play_quick_ack(text)
            if payload:
                speaker.push(payload)
            speaker.finish()
            speaker.wait(timeout=120)

        def transcribe_pcm(pcm: bytes) -> str:
            """PCM → 临时 WAV → ASR；供待机回退唤醒使用。"""
            fd, path = tempfile.mkstemp(suffix='.wav', prefix='utt-')
            with os.fdopen(fd, 'wb') as f:
                with wave.open(f, 'wb') as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(cfg.audio.sample_rate)
                    w.writeframes(pcm)
            try:
                return asr.transcribe(path)
            finally:
                os.unlink(path)

        with mic:
            for frame in mic.frames():
                if stop_event.is_set():
                    break
                is_speech = vad.is_speech(frame)

                # ── 待机：检测唤醒 ──
                if not awake:
                    if kws is not None:
                        if kws.detect(frame):
                            awake = True
                            turn_start = None
                            state.add_event('唤醒', level='info')
                            print('✅ 唤醒（KWS）')
                            # 唤醒时若有朗读在播（含轮次结束后仍在播的），
                            # 先停掉，避免唤醒应答和旧播报叠在一起
                            try:
                                from . import interrupt as ipc
                                if ipc.request_interrupt():
                                    print('🛑 唤醒：停掉正在播放的语音')
                            except Exception:  # noqa: BLE001
                                pass
                            speaker.play_wake_reply(tick=mic.drain)
                            tail = time.time() + 0.15
                            while time.time() < tail:
                                mic.drain()
                                time.sleep(0.02)
                            buf.reset()
                            kws.reset()
                            awake_until = time.time() + cfg.wake.active_sec
                        continue
                    # KWS 不可用（模型缺失/加载失败/backend=vad_asr）：
                    # 用 VAD 切一句 → ASR → 文本匹配唤醒词。
                    if not buf.add(frame, is_speech):
                        continue
                    pcm = buf.get_utterance()
                    buf.reset()
                    if len(pcm) < 1600:
                        continue
                    try:
                        raw = transcribe_pcm(pcm)
                    except Exception as e:  # noqa: BLE001
                        log.warning('回退唤醒 ASR 失败: %s', str(e)[:120])
                        continue
                    text = matcher.strip_ack(raw or '')
                    if not (matcher.match(text)
                            or matcher.strip_wake(text) is not None):
                        continue
                    awake = True
                    turn_start = None
                    state.add_event('唤醒（ASR 回退）', level='info')
                    print('✅ 唤醒（ASR 回退）')
                    try:
                        from . import interrupt as ipc
                        if ipc.request_interrupt():
                            print('🛑 唤醒：停掉正在播放的语音')
                    except Exception:  # noqa: BLE001
                        pass
                    speaker.play_wake_reply(tick=mic.drain)
                    tail = time.time() + 0.15
                    while time.time() < tail:
                        mic.drain()
                        time.sleep(0.02)
                    buf.reset()
                    awake_until = time.time() + cfg.wake.active_sec
                    continue

                # 正在说话时持续续期，避免长句说到一半被判定超时
                if is_speech:
                    awake_until = time.time() + cfg.wake.active_sec
                    if turn_start is None:
                        turn_start = time.time()

                # ── 唤醒窗口过期（已经开口成句时不要打断）──
                if time.time() > awake_until and not buf.has_speech:
                    awake = False
                    turn_start = None
                    state.add_event('超时回到待机', level='info')
                    print('💤 超时回到待机')
                    kws and kws.reset()
                    continue

                # ── 已唤醒：VAD 切句 ──
                if not buf.add(frame, is_speech):
                    continue
                pcm = buf.get_utterance()
                buf.reset()
                turn_start = turn_start or time.time()
                if len(pcm) < 1600:      # <0.1s 视为噪声
                    turn_start = None
                    continue

                t_asr0 = time.time()
                fd, path = tempfile.mkstemp(suffix='.wav', prefix='utt-')
                with os.fdopen(fd, 'wb') as f:
                    with wave.open(f, 'wb') as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(cfg.audio.sample_rate)
                        w.writeframes(pcm)
                try:
                    raw = asr.transcribe(path)
                finally:
                    os.unlink(path)
                asr_ms = (time.time() - t_asr0) * 1000
                text = matcher.strip_ack(raw or '')
                if text != (raw or ''):
                    print('📝 识别:', raw, '→（已去掉唤醒应答残留）', text or '(空)')
                else:
                    print('📝 识别:', text or '(空)')
                if not text:
                    state.add_event('ASR 返回空文本', level='warn')
                    turn_start = None
                    continue

                rest = matcher.strip_wake(text)
                if rest is not None:
                    text = rest          # 唤醒词后紧跟指令
                    if not text:
                        awake_until = time.time() + cfg.wake.active_sec
                        continue
                if text in ('退出', '再见', '结束'):
                    speak('好的，再见。')
                    state.add_event('用户退出', level='info')
                    break

                # ── 发送 LLM：增量流式收文字；朗读由 LLM 调 MCP 的
                # tts_speak 决定，本进程不参与播放 ──
                t_llm0 = time.time()
                timing: dict[str, float] = {'asr_ms': asr_ms}
                interrupted = False
                barge_hit.clear()          # 复用常驻监听线程的共享事件
                monitor_stop = threading.Event()

                answer_parts: list[str] = []
                error_text = ''
                try:
                    llm.send(text)
                    for chunk in llm.wait_reply_deltas(
                            int(t_llm0 * 1000), cfg.llm.timeout,
                            cancel=lambda: (barge_hit.is_set()
                                            or stop_event.is_set())):
                        if barge_hit.is_set() or stop_event.is_set():
                            print('[调试] 打断/退出，跳过剩余 LLM 输出')
                            break
                        if 'llm_first_ms' not in timing:
                            timing['llm_first_ms'] = (
                                time.time() - t_llm0) * 1000
                        if chunk.kind == 'error':
                            error_text = chunk.text
                            print('❌ %s' % chunk.text)
                            answer_parts.append(chunk.text)
                            # 出错必须让用户听到：本地播报，不走 MCP
                            try:
                                speaker.reset()
                                speaker.push(chunk.text)
                                speaker.finish()
                                speaker.wait(timeout=15)
                            except Exception:  # noqa: BLE001
                                pass
                            break
                        print('🤖 %s' % chunk.text[:40].replace('\n', ' '))
                        answer_parts.append(chunk.text)
                    # 被打断同样留在活跃窗口，方便用户接着说
                    interrupted = barge_hit.is_set()
                    monitor_stop.set()
                    barge_hit.set()
                except Exception as e:  # noqa: BLE001
                    error_text = str(e)[:160]
                    log.exception('本轮失败')
                    state.add_event('本轮失败: %s' % error_text, level='error')
                    monitor_stop.set()
                    barge_hit.set()
                    # 让用户听到明确失败，而不是静默
                    try:
                        speaker.reset()
                        speaker.push('抱歉，这轮我没答上来。')
                        speaker.finish()
                        speaker.wait(timeout=15)
                    except Exception:  # noqa: BLE001
                        pass
                timing['total_ms'] = (time.time() - (turn_start or t_asr0)) * 1000
                turn_start = None
                state.record_turn(
                    user=text, assistant=''.join(answer_parts),
                    interrupted=interrupted, error=error_text, timings=timing)

                # 播报期间麦克风仍在采集：清掉积压的自身声音（含扬声器
                # 延迟余音），再决定回待机还是继续听，避免把助手的
                # 回复当成下一轮指令。
                tail = time.time() + 0.15
                while time.time() < tail:
                    mic.drain()
                    time.sleep(0.02)
                mic.drain()
                buf.reset()
                if interrupted:
                    # 被打断：留在活跃窗口继续听下一个问题
                    speaker.reset()
                    barge and barge.reset()
                    awake = True
                    awake_until = time.time() + cfg.wake.active_sec
                    print('👂 已停止播报，继续聆听')
                else:
                    awake = False
                    kws and kws.reset()
                    barge and barge.reset()
                    print('💤 本轮结束，回到待机')
    except KeyboardInterrupt:
        state.add_event('用户 Ctrl+C 退出', level='info')
    except Exception as e:  # noqa: BLE001
        log.exception('主循环异常')
        state.add_event('主循环异常: %s' % str(e)[:160], level='error')
    finally:
        try:
            if 'old_term' in locals():
                signal.signal(signal.SIGTERM, old_term)
            if 'old_int' in locals():
                signal.signal(signal.SIGINT, old_int)
        except Exception:  # noqa: BLE001
            pass
        try:
            if speaker is not None:
                speaker.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            if synth is not None:
                synth.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if webui is not None:
                webui.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            if mic is not None:
                mic.stop()
        except Exception:  # noqa: BLE001
            pass
        lock.release()
        state.add_event('进程退出', level='info')
    print('已退出。')
    return 0


def main() -> int:
    from .config import load_env_file
    load_env_file()
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'health'
    if cmd == 'health':
        return cmd_health()
    if cmd == 'doctor':
        return cmd_doctor()
    if cmd == 'say':
        return cmd_say(' '.join(sys.argv[2:]) or '你好，我是语音助手。')
    if cmd == 'bench-tts':
        return cmd_bench_tts()
    if cmd == 'auto':
        return cmd_auto()
    if cmd == 'mcp':
        from .mcp_server import main as mcp_main
        return mcp_main(sys.argv[2:])
    print(__doc__)
    return 1


if __name__ == '__main__':
    sys.exit(main())
