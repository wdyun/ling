# -*- coding: utf-8 -*-
"""文本切分与预取策略：把长文本切成适合流式 TTS 的段落。

核心逻辑（从旧脚本的 _split_sentences 迁移）：
  1) 贪心累积：凑够 MIN_SEG_CHARS 后遇句末标点就收束一段，硬上限 SEG_CHARS
  2) 超长句在逗号/空格处再切，避免单块过大
  3) 全文不超过 FIRST_MAX 字则整段合成，不拆首句（避免首句太短导致播完后卡顿）
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class SegConfig:
    """切分参数。"""
    seg_chars: int = 35       # 每段字数上限
    first_max: int = 30       # 全文不超过此字数则整段合成
    max_read: int = 600       # 单次播报最大字符数

    @property
    def min_seg_chars(self) -> int:
        """过短段合并阈值（SEG_CHARS 的一半，至少 8）。"""
        return max(8, self.seg_chars // 2)


_LATIN_RE = re.compile(r'[A-Za-z]')
_CJK_RE = re.compile(r'[\u4e00-\u9fff]')
# 混合行里的长英文短语（≥15 字符的英文串，含空格/英文标点）
_EN_PHRASE_RE = re.compile(r"[A-Za-z][A-Za-z0-9 ,.;:!?'\"]{14,}")


def strip_non_chinese(text: str) -> str:
    """删掉英文为主的无关内容（LLM 常泄漏英文思考过程/旁白）。

    规则：
      1) 一行有英文但没有汉字 → 整行删（纯英文思考过程）；
      2) 中英混合行 → 只删其中 ≥15 字符的英文短语，保留中文和
         短术语（如"用 Python 写脚本"里的 Python）。
    """
    out = []
    for line in text.splitlines():
        latin = len(_LATIN_RE.findall(line))
        if not latin:
            out.append(line)
            continue
        cjk = len(_CJK_RE.findall(line))
        if cjk == 0:
            continue                      # 纯英文行 → 丢
        out.append(_EN_PHRASE_RE.sub(' ', line))
    return '\n'.join(out)


def clean_for_speech(text: str, max_read: int = 600) -> str:
    """清理文本，适合语音播报：去掉 Markdown、代码块、英文旁白、过长截断。"""
    text = re.sub(r'```.*?```', '（代码段已省略）', text, flags=re.S)
    text = re.sub(r'`([^`]*)`', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'^[#>*\s-]+', '', text, flags=re.M)
    text = re.sub(r'[*_#>|]', '', text)
    text = strip_non_chinese(text)
    text = re.sub(r'\n{2,}', '\n', text).strip()
    if len(text) > max_read:
        text = text[:max_read] + '。内容较长，完整回答请看屏幕。'
    return text


def split_sentences(text: str, config: SegConfig | None = None) -> list[str]:
    """把文本切成适合流式 TTS 的段落。

    返回段落列表，每段约 SEG_CHARS 字（默认 35）。
    全文不超过 FIRST_MAX 字时整段返回，不拆。
    """
    cfg = config or SegConfig()

    # 全文较短：整段合成，不拆首句
    if len(text) <= cfg.first_max:
        return [text]

    max_chars = cfg.seg_chars
    min_chars = cfg.min_seg_chars
    END = '。！？!?\n'
    SUB = '，、；：,;:  '

    # 1) 最小单元：句末标点收束；超长句在次级标点/空格处切开
    units = []
    for raw in text.split('\n'):
        buf = ''
        for ch in raw:
            buf += ch
            if ch in END:
                if buf.strip():
                    units.append(buf.strip())
                buf = ''
            elif ch in SUB and len(buf) >= max_chars:
                if buf.strip():
                    units.append(buf.strip())
                buf = ''
        if buf.strip():
            units.append(buf.strip())

    # 2) 贪心累积：够长了就在句末标点收束，避免碎段
    merged, cur = [], ''
    for u in units:
        if not cur:
            cur = u
            continue
        if len(cur) + len(u) > max_chars:
            merged.append(cur)
            cur = u
            continue
        cur += u
        if len(cur) >= min_chars and (cur[-1] in END or len(cur) >= max_chars):
            merged.append(cur)
            cur = ''
    if cur.strip():
        merged.append(cur)
    return [m for m in merged if m]