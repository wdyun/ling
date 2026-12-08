# -*- coding: utf-8 -*-
"""拼音 → sherpa-onnx KWS 词表 token 转换。

背景：wenetspeech KWS 模型词表（227 个 token）里没有汉字，关键词最终是
「声母 + 带调韵母」的 token 序列（如 贾维斯 = ``j iǎ w éi s ī``）。
以前靠 kws.py 里手写的 pinyin_map 把汉字映射过去，自定义新词遇到
map 没有的字就被"词表外字符"跳过——用户直接在配置里写拼音才是正道。

支持的输入形式（音节之间用空格分隔，不做连写自动切分，避免歧义）：

- 声调数字：``jia1 wei2 si1``
- 声调符号：``jiǎ wéi sī``
- 无声调：  ``xiao di`` → 展开为词表中存在的所有声调变体
  （等效自动覆盖同音字；词表里还有轻声 token 的也会带上）

``v`` 按 ``ü`` 处理（``nv3`` → ``n ǚ``）。
"""
from __future__ import annotations

import re
import unicodedata

# 本词表把 y/w 也当声母用（'一' = y ī）
_INITIALS = frozenset({
    'b', 'p', 'm', 'f', 'd', 't', 'n', 'l',
    'g', 'k', 'h', 'j', 'q', 'x', 'zh', 'ch', 'sh',
    'r', 'z', 'c', 's', 'y', 'w',
})
_SINGLE_INITIALS = 'bpmfdtnlgkhjqxrcszyw'

# 带调字符 → (基字母, 声调)
_MARK_TONES: dict[str, tuple[str, int]] = {}
for _base, _marks in (('a', 'āáǎà'), ('e', 'ēéěè'), ('i', 'īíǐì'),
                      ('o', 'ōóǒò'), ('u', 'ūúǔù'), ('ü', 'ǖǘǚǜ'),
                      ('n', 'ńň')):
    for _tone, _mark in enumerate(_marks, 1):
        _MARK_TONES[_mark] = (_base, _tone)

# 音节：可带调符号的字母串 + 可选声调数字
_SYL_RE = re.compile(
    r'^([a-züvāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜńň]+)([1-5]?)$')

# 整词是否为拼音输入（ASCII 字母/数字/带调字母/空格）
_PINYIN_RE = re.compile(r'^[a-züvāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ0-9\s]+$',
                        re.IGNORECASE)


def is_pinyin(text: str) -> bool:
    """该关键词是否按拼音处理（纯 ASCII 系字母，无汉字）。"""
    return bool(_PINYIN_RE.match(text.strip())) and bool(
        re.search(r'[a-z]', text, re.IGNORECASE))


def strip_marks(s: str) -> str:
    """去掉声调符号但保留两点符：'iǎo'→'iao'、'ǜ'→'ü'、'ù'→'u'。

    必须保留 U+0308（分音符），否则 'ǜ' 会退化成 'u'，和 'ù' 撞成
    同一个 (基韵母, 声调) 键——索引里谁先注册全看集合迭代顺序
    （随进程哈希种子变化），导致偶发的错误编码。
    """
    decomposed = unicodedata.normalize('NFD', s)
    stripped = ''.join(c for c in decomposed
                       if not unicodedata.combining(c) or c == '\u0308')
    return unicodedata.normalize('NFC', stripped)


def _tone_of(text: str) -> int:
    """从带调字符推断声调；没有则返回 0。"""
    for ch in text:
        if ch in _MARK_TONES:
            return _MARK_TONES[ch][1]
    return 0


class PinyinIndex:
    """从模型 tokens.txt 词表构建的音节 → token 索引。"""

    def __init__(self, vocab):
        self.vocab = set(vocab)
        self._initials: set[str] = set()
        self._toned: dict[tuple[str, int], str] = {}   # (基韵母, 调) → token
        self._plain: set[str] = set()                 # 无声调韵母（轻声用）
        for tok in self.vocab:
            if (not tok or tok[0] == '<' or tok.startswith('#')
                    or tok == '○'):
                continue
            if tok.isascii() and tok.islower():
                if tok in _INITIALS:
                    self._initials.add(tok)
                else:
                    self._plain.add(tok)
                continue
            tone = _tone_of(tok)
            if tone:
                base = strip_marks(tok)
                self._toned.setdefault((base, tone), tok)

    def syllable_variants(self, syl: str) -> list[list[str]]:
        """单个音节 → token 序列列表（无声调输入会有多个变体）。

        无法编码（音节非法 / 词表缺 token）时返回空列表。
        """
        s = syl.strip().lower().replace('v', 'ü')
        m = _SYL_RE.match(s)
        if not m:
            return []
        body, tone_s = m.group(1), m.group(2)
        tone = int(tone_s) if tone_s else _tone_of(body)

        initial, final = '', body
        for ini in ('zh', 'ch', 'sh'):
            if body.startswith(ini):
                initial, final = ini, body[len(ini):]
                break
        else:
            if body[:1] in _SINGLE_INITIALS:
                initial, final = body[0], body[1:]
        if initial and initial not in self._initials:
            return []
        if not final:
            return []
        base = strip_marks(final)
        head = [initial] if initial else []

        out: list[list[str]] = []
        tones = (1, 2, 3, 4) if tone == 0 else (tone,)
        for t in tones:
            tok = self._toned.get((base, t))
            if tok is not None:
                out.append(head + [tok])
        if tone == 0 and base in self._plain:
            out.append(head + [base])
        return out

    def keyword_variants(self, text: str) -> list[list[str]]:
        """整个拼音关键词 → token 序列列表；任一句音节无法编码则返回空。

        多音节无声调时做笛卡尔积；超过 64 行退化为每音节取第一个变体，
        避免关键词 FST 膨胀。
        """
        per: list[list[list[str]]] = []
        for syl in text.split():
            vs = self.syllable_variants(syl)
            if not vs:
                return []
            per.append(vs)
        if not per:
            return []
        total = 1
        for vs in per:
            total *= len(vs)
        if total > 64:
            per = [vs[:1] for vs in per]
        seqs: list[list[str]] = [[]]
        for vs in per:
            seqs = [b + v for b in seqs for v in vs]
        return seqs