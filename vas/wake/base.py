# -*- coding: utf-8 -*-
"""唤醒词检测抽象接口。

策略模式：上层只依赖 WakeDetector，不关心背后是 KWS 模型还是 VAD+ASR。
新后端只要实现 detect() 即可接入。
"""
from __future__ import annotations

import abc
import re

# 唤醒应答（随机池：唉在的/在呢/来了/嗯哼/诶你好/在的在的/听到啦）
# 可能被麦克风录进提问，ASR 结果里会带这些开头。允许中间有标点/空格。
# 注意"在吗"这类正常提问不能误剥：在 后必须跟 的/地/得/呢 才算应答。
_ACK_PREFIX_RE = re.compile(
    r'^\s*(?:[唉哎诶欸爱埃艾嗯唔]+[\s，,、。.]*)?'
    r'(?:在[\s，,、。.]*[的地得呢]|听到了?啦?|来了|你好|哼)'
    r'[\s，,、。.！!？?：:；;]*')


class WakeDetector(abc.ABC):
    """唤醒词检测接口。"""

    #: 后端名称
    name: str = 'abstract'

    @abc.abstractmethod
    def detect(self, frame: bytes) -> bool:
        """检测一帧音频是否包含唤醒词。返回 True 表示命中。

        注意：KWS 模型需要多帧累积，单次调用可能返回 False；
        调用方应持续喂帧，直到某次返回 True。
        """
        raise NotImplementedError

    def reset(self) -> None:
        """重置内部状态（如 KWS 流）。默认空实现。"""

    def warmup(self) -> None:
        """可选预热（加载模型等）。默认空实现。"""

    def health(self) -> dict:
        """健康信息。默认返回名称。"""
        return {'backend': self.name}


class WakeMatcher:
    """文本层面的唤醒词匹配（模糊变体、拼音容错）。

    用于 VAD+ASR 回退方案：先转写，再匹配文本。
    """

    def __init__(self, wake_words: list[str]):
        self.wake_words = [w.lower() for w in wake_words]

    def match(self, text: str) -> bool:
        """判断文本是否命中唤醒词（精确或模糊）。"""
        import re
        t = re.sub(r'[\s，。、！？,.!?;；:：""\'\'"]+', '', text).lower()
        if not t:
            return False
        # 1) 精确匹配
        for w in self.wake_words:
            if w in t:
                return True
        # 2) 模糊匹配："小"+"di"类字
        xiao_set = set('贾加甲嘉家')
        di_set = set('维斯思斯丝s')
        if any(c in xiao_set for c in t) and any(c in di_set for c in t):
            return True
        return False

    def strip_ack(self, text: str) -> str:
        """去掉被误录进提问的唤醒应答（"唉，在的"等）。"""
        t = text.strip()
        while True:
            stripped = _ACK_PREFIX_RE.sub('', t, count=1).strip()
            if stripped == t:
                return t
            t = stripped

    def strip_wake(self, text: str) -> str | None:
        """剥掉唤醒词部分，返回剩余内容（可能为空）。未命中返回 None。"""
        t = re.sub(r'[\s，。、！？,.!?;；:：""\'\'"]+', '', text).lower()
        if not t:
            return None
        for w in self.wake_words:
            if w in t:
                rest = re.sub(r'[\s，。、！？,.!?;；:：""\'\'"]+', '', t.replace(w, '')).strip()
                return rest or ''
        # 模糊匹配：剥掉"小"类和"di"类字
        xiao_set = set('贾加甲嘉家')
        di_set = set('维斯思斯丝s')
        if any(c in xiao_set for c in t) and any(c in di_set for c in t):
            rest = ''.join(c for c in t if c not in xiao_set and c not in di_set).strip()
            return rest or ''
        return None