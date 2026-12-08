# -*- coding: utf-8 -*-
"""Voice Assistant 核心包：语音对话闭环。

架构：
  麦克风 → VAD 切句 → ASR 转写 → 唤醒词检测 → LLM 会话 → TTS 合成 → 播放器

策略模式 + 适配器：
  各层（TTS/ASR/唤醒/LLM）都定义抽象接口，具体后端通过适配器实现。
  上层只依赖接口，更换后端无需改动业务逻辑。

用法示例（自动模式）：
  from vas.config import Config
  from vas.tts import FallbackSynthesizer, CosyVoiceHTTP, EdgeTTS
  from vas.asr import FallbackTranscriber, SenseVoice, Whisper
  from vas.audio import MicrophoneStream, AudioPlayer, VAD, UtteranceBuffer
  from vas.wake import SherpaKWS
  from vas.llm import OpenCodeCLI
  from vas.segment import clean_for_speech, split_sentences, SegConfig

  cfg = Config.load()
  synth = FallbackSynthesizer([CosyVoiceHTTP(cfg.tts.url), EdgeTTS()])
  asr = FallbackTranscriber([SenseVoice(cfg.asr.sensevoice_model), Whisper()])
  wake = SherpaKWS(cfg.wake.kws_dir, cfg.wake.wake_words)
  llm = OpenCodeCLI(cfg.llm.cli_bin, cfg.llm.session, cfg.llm.nothink)
  mic = MicrophoneStream(cfg.audio.sample_rate)
  vad = VAD(cfg.audio.sample_rate)
  player = AudioPlayer()

  # ... 主循环：录音 → VAD → 转写 → 唤醒检测 → LLM → TTS → 播放
"""
__version__ = '0.4.0'