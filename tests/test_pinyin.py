# -*- coding: utf-8 -*-
"""拼音关键词输入测试：音节 → KWS 词表 token 编码。

模型词表（声母 + 带调韵母）来自真实 sherpa-onnx KWS 模型目录；
模型不存在时跳过（与 test_pipeline.TestBargeKeywords 同一约定）。
"""
import os

import pytest

from vas.wake.pinyin import PinyinIndex, is_pinyin

MODEL_DIR = os.path.expanduser(
    '~/models/sherpa-kws/'
    'sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01')


def _vocab():
    path = os.path.join(MODEL_DIR, 'tokens.txt')
    if not os.path.isfile(path):
        pytest.skip('KWS 模型不存在')
    with open(path, encoding='utf-8') as f:
        return {line.split()[0] for line in f if line.split()}


@pytest.fixture(scope='module')
def index():
    return PinyinIndex(_vocab())


class TestIsPinyin:
    def test_pinyin(self):
        assert is_pinyin('jia1 wei2 si1')
        assert is_pinyin('jiǎ wéi sī')
        assert is_pinyin('xiao')

    def test_not_pinyin(self):
        assert not is_pinyin('贾维斯')
        assert not is_pinyin('')
        assert not is_pinyin('123')       # 没有字母
        assert not is_pinyin('jarvis!')   # 含非拼音字符


class TestSyllable:
    def test_tone_number(self, index):
        assert index.syllable_variants('jia1') == [['j', 'iā']]
        assert index.syllable_variants('ting3') == [['t', 'ǐng']]
        assert index.syllable_variants('zhi4') == [['zh', 'ì']]
        assert index.syllable_variants('si1') == [['s', 'ī']]

    def test_tone_mark(self, index):
        assert index.syllable_variants('jiǎ') == [['j', 'iǎ']]
        assert index.syllable_variants('tíng') == [['t', 'íng']]

    def test_no_tone_expands(self, index):
        vs = index.syllable_variants('xiao')
        assert len(vs) > 1                # 无声调 → 多个声调变体
        for seq in vs:
            assert seq[0] == 'x'
            assert all(t in index.vocab for t in seq)

    def test_neutral_tone_plain_final(self, index):
        assert ['l', 'e'] in index.syllable_variants('le')

    def test_v_as_uumlaut(self, index):
        assert index.syllable_variants('nv4') == [['n', 'ǜ']]
        assert index.syllable_variants('lu4') == [['l', 'ù']]

    def test_strip_marks_keeps_diaeresis(self):
        from vas.wake.pinyin import strip_marks
        assert strip_marks('ǜ') == 'ü'
        assert strip_marks('ù') == 'u'
        assert strip_marks('iǎo') == 'iao'

    def test_unencodable(self, index):
        assert index.syllable_variants('aaa') == []
        assert index.syllable_variants('') == []


class TestIndexIntegrity:
    def test_no_ambiguous_toned_tokens(self):
        """两个不同 token 不得映射到同一 (基韵母, 声调)。

        回归：ǜ/ù 曾都剥成 'u'+4调，索引结果随哈希种子漂移。
        """
        from vas.wake.pinyin import _tone_of, strip_marks
        seen: dict[tuple, str] = {}
        for tok in _vocab():
            if (tok.isascii() or not tok or tok[0] == '<'
                    or tok.startswith('#') or tok == '○'):
                continue
            tone = _tone_of(tok)
            if not tone:
                continue
            key = (strip_marks(tok), tone)
            if key in seen and seen[key] != tok:
                pytest.fail('歧义映射: %r 与 %r 同为 %r'
                            % (seen[key], tok, key))
            seen[key] = tok


class TestKeyword:
    def test_full_keyword(self, index):
        assert index.keyword_variants('jia1 wei2 si1') == [
            ['j', 'iā', 'w', 'éi', 's', 'ī']]

    def test_bad_syllable_kills_keyword(self, index):
        assert index.keyword_variants('jia1 xyz2') == []

    def test_variant_cap(self, index):
        # 三音节全无声调：笛卡尔积 4×4×5=80 > 64，退化为每音节取第一变体
        seqs = index.keyword_variants('xiao ming da')
        assert seqs == [['x', 'iāo', 'm', 'īng', 'd', 'ā']]


class TestWriteKeywords:
    """端到端：SherpaKWS._write_keywords 生成的关键词文件内容。"""

    def _write(self, words):
        from vas.wake import SherpaKWS
        k = SherpaKWS(MODEL_DIR, words)
        k.set_custom_keywords(words)
        return k._write_keywords()

    def test_pinyin_keyword_file(self):
        path = self._write(['jia1 wei2 si1', 'ting2 zhi3'])
        try:
            with open(path, encoding='utf-8') as f:
                content = f.read()
            # 标签中空格替换为下划线（sherpa-onnx 的 @标签不能含空格）
            assert 'j iā w éi s ī @jia1_wei2_si1' in content
            assert 't íng zh ǐ @ting2_zhi3' in content
        finally:
            os.unlink(path)
            os.rmdir(os.path.dirname(path))

    def test_chinese_and_pinyin_mixed(self):
        path = self._write(['停止', 'xiao ming2'])
        try:
            with open(path, encoding='utf-8') as f:
                content = f.read()
            assert '@停止' in content
            assert 'm íng @xiao_ming2' in content
        finally:
            os.unlink(path)
            os.rmdir(os.path.dirname(path))

    def test_unencodable_skipped_with_valid_sibling(self):
        path = self._write(['aaa bbb', 'jia1 wei2 si1'])
        try:
            with open(path, encoding='utf-8') as f:
                content = f.read()
            assert '@aaa_bbb' not in content
            assert '@jia1_wei2_si1' in content
        finally:
            os.unlink(path)
            os.rmdir(os.path.dirname(path))

    def test_labels_have_no_spaces_and_all_tokens_in_vocab(self):
        """回归：线上配置词（含空格拼音）曾使 C++ 把 di2 当 token 而崩溃。

        验证生成的每一行：@ 前所有 token 都在词表中，@ 后标签无空格。
        """
        words = ['小迪', 'xiao3 di2', '停下', 'ting2 zhi3', 'jia1 wei2 si1']
        path = self._write(words)
        try:
            vocab = _vocab()
            with open(path, encoding='utf-8') as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
            assert lines
            for ln in lines:
                toks, _, label = ln.partition('@')
                assert ' ' not in label
                for t in toks.split():
                    assert t in vocab, '词表外 token %r（行：%r）' % (t, ln)
        finally:
            os.unlink(path)
            os.rmdir(os.path.dirname(path))