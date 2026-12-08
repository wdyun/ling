# -*- coding: utf-8 -*-
"""sherpa-onnx KWS 唤醒词检测适配器。

本地关键词模型（zipformer，3.3M），专门听唤醒词，比 VAD+ASR 快得多。
需要持续喂帧，累积到一定长度后检测是否命中。
"""
from __future__ import annotations

import glob
import os
import sys
import tempfile

from .base import WakeDetector


class SherpaKWS(WakeDetector):
    """sherpa-onnx KeywordSpotter（zipformer 关键词模型）。"""

    name = 'sherpa-kws'

    def __init__(self, model_dir: str, keywords: list[str], sample_rate: int = 16000,
                 keywords_threshold: float = 0.25, keywords_score: float = 1.0):
        self.model_dir = os.path.expanduser(model_dir)
        self.keywords = keywords
        self.sample_rate = sample_rate
        self._kw_threshold = keywords_threshold
        self._kw_score = keywords_score
        #: 是否用户显式指定了关键词（决定用自带文件还是现场生成）
        self._custom = False
        self._kws = None
        self._stream = None

    def set_custom_keywords(self, keywords: list[str]) -> None:
        """显式设置自定义关键词（会在加载时现场生成关键词文件）。"""
        self.keywords = keywords
        self._custom = True

    def _onnx(self, role: str, suffix: str = '') -> str:
        """按角色找 onnx 模型文件，兼容不同 checkpoint 的 epoch 命名。

        优先非 int8 版本；suffix 为空时匹配 `<role>-epoch-*.onnx`，
        找不到再放宽到 `<role>-*.onnx`。
        """
        def _non_int8(paths):
            return [p for p in paths
                    if '.int8.' not in os.path.basename(p)]

        cands = _non_int8(sorted(glob.glob(
            os.path.join(self.model_dir, '%s-%s*.onnx' % (role, suffix)))))
        if not cands:
            cands = _non_int8(sorted(glob.glob(
                os.path.join(self.model_dir, '%s-*.onnx' % role))))
        if not cands:
            raise FileNotFoundError(
                '%s 模型未找到: %s' % (role, self.model_dir))
        return cands[0]

    def _model_files(self) -> tuple[str, str, str]:
        """定位 encoder/decoder/joiner；decoder/joiner 跟 encoder 同一 checkpoint。"""
        encoder = self._onnx('encoder')
        base = os.path.basename(encoder)
        suffix = base[len('encoder') + 1:-len('.onnx')]   # 如 epoch-12-avg-2-chunk-16-left-64
        return (encoder,
                self._onnx('decoder', suffix),
                self._onnx('joiner', suffix))

    def _load(self):
        """懒加载 KWS 模型。"""
        if self._kws is not None:
            return
        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError('未找到 KWS 模型目录: %s' % self.model_dir)
        import sherpa_onnx
        # 关键词文件：优先用模型目录自带的 keywords-both.txt（已验证能被词表编码），
        # 只有显式传入自定义关键词时才现场生成。
        # 注意：模型词表里没有"思/加/甲"等字，自己拼的变体会编码失败。
        builtin = os.path.join(self.model_dir, 'keywords-both.txt')
        if self._custom or not os.path.isfile(builtin):
            kw_file = self._write_keywords()
        else:
            kw_file = builtin
        print('[sherpa-kws] 加载模型…', file=sys.stderr)
        encoder, decoder, joiner = self._model_files()
        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=os.path.join(self.model_dir, 'tokens.txt'),
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            keywords_file=kw_file,
            num_threads=2, provider='cpu',
            keywords_threshold=self._kw_threshold,
            keywords_score=self._kw_score)
        self._stream = self._kws.create_stream()
        print('[sherpa-kws] 模型就绪', file=sys.stderr)

    def _write_keywords(self) -> str:
        """把关键词列表转成 KWS 关键词文件（汉字→拼音 token）。

        只保留模型词表里存在的 token；编码不了的字会跳过整个关键词并告警，
        避免 sherpa-onnx 加载时直接报错。
        """
        pinyin_map = {
            '贾': 'j iǎ', '维': 'w éi', '斯': 's ī', '思': 's ī',
            '小': 'x iǎo', '迪': 'd í', '笛': 'd í', '低': 'd ī', '地': 'd ì',
            '敌': 'd í', '帝': 'd ì', '狄': 'd í', '弟': 'd ì', '的': 'd e',
            # 唤醒词「灵」系列（token 已按模型词表逐个校验存在）
            '灵': 'l íng', '犀': 'x ī', '儿': 'ér',
            # 打断词（已按模型词表逐个校验 token 存在）
            '退': 't uì', '出': 'ch ū', '结': 'j ié', '束': 'sh ù',
            '闭': 'b ì', '嘴': 'z uǐ', '别': 'b ié', '说': 'sh uō',
            '了': 'l e', '停': 't íng', '一': 'y ī', '下': 'x ià',
            '止': 'zh ǐ', '等': 'd ěng', '暂': 'z àn', '点': 'd iǎn',
            '声': 'sh ēng',
        }
        # 模型词表（用于校验 token 是否存在）
        vocab = set()
        tokens_path = os.path.join(self.model_dir, 'tokens.txt')
        if os.path.isfile(tokens_path):
            with open(tokens_path, encoding='utf-8') as f:
                for line in f:
                    parts = line.split()
                    if parts:
                        vocab.add(parts[0])
        from .pinyin import PinyinIndex, is_pinyin
        pinyin_index = PinyinIndex(vocab) if vocab else None
        lines = []
        for w in self.keywords:
            w = w.strip()
            if not w:
                continue
            # 标签不能含空格：sherpa-onnx 解析 "@标签" 后仍会把行内后续
            # 词当 token 编码（'xiao3 di2' 曾致 di2 被当 token 而崩溃）。
            # 标签只用于调试显示（detect 返回 bool，不比对标签），去空格无副作用。
            label = w.replace(' ', '_').replace('@', '')
            # 拼音输入（jia1 wei2 si1 / jiǎ wéi sī / 无声调 xiao di）：
            # 直接按 声母+带调韵母 token 编码，不依赖手写汉字映射表
            if is_pinyin(w):
                seqs = (pinyin_index.keyword_variants(w)
                        if pinyin_index else [])
                if not seqs:
                    sys.stderr.write(
                        '[sherpa-kws] 拼音关键词"%s"无法编码，已跳过'
                        '（检查音节拼写与空格分隔）\n' % w)
                    continue
                for seq in seqs:
                    lines.append('%s @%s' % (' '.join(seq), label))
                continue
            seq_chars = []
            for c in w:
                tok = pinyin_map.get(c, c)
                for t in tok.split():
                    if vocab and t not in vocab:
                        seq_chars = None
                        break
                if seq_chars is None:
                    break
                seq_chars.append(tok)
            if seq_chars is None:
                sys.stderr.write(
                    '[sherpa-kws] 关键词"%s"含词表外字符，已跳过'
                    '（可改用拼音输入，如 jia1 wei2 si1）\n' % w)
                continue
            lines.append('%s @%s' % (' '.join(seq_chars), label))
        if not lines:
            raise ValueError('所有关键词都无法被模型词表编码: %s' % self.keywords)
        path = os.path.join(tempfile.mkdtemp(prefix='kws-kw-'), 'keywords.txt')
        with open(path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        return path

    def detect(self, frame: bytes) -> bool:
        """检测一帧音频是否包含唤醒词。

        注意：KWS 需要多帧累积，单次调用可能返回 False；
        调用方应持续喂帧，直到某次返回 True。
        """
        if self._kws is None:
            self._load()
        import numpy as np
        arr = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        self._stream.accept_waveform(self.sample_rate, arr)
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
        hit = self._kws.get_result(self._stream)
        if hit:
            print('[sherpa-kws] 命中: %s' % hit, file=sys.stderr)
            return True
        return False

    def reset(self) -> None:
        """重置流（清掉残留音频）。"""
        if self._stream and self._kws:
            self._kws.reset_stream(self._stream)

    def warmup(self) -> None:
        self._load()

    def health(self) -> dict:
        return {
            'backend': self.name,
            'model_dir': self.model_dir,
            'loaded': self._kws is not None,
            'exists': os.path.isdir(self.model_dir),
        }