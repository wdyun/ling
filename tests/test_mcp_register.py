# -*- coding: utf-8 -*-
"""OpenCode MCP 注册测试：全部用临时配置文件，不碰真实 OpenCode。"""
import json
import os
import re
import subprocess
import sys

import pytest

from vas import mcp_register
from vas.mcp_register import ensure_registered, status, validate

BASE_CFG = '{\n  "$schema": "https://opencode.ai/config.json"\n}\n'


def _write_cfg(tmp_path, text, name='opencode.jsonc'):
    p = tmp_path / name
    p.write_text(text, encoding='utf-8')
    return str(p)


class TestEnsureRegistered:
    def test_registers_into_plain_config(self, tmp_path):
        path = _write_cfg(tmp_path, BASE_CFG)
        res = ensure_registered(path)
        assert res.state == 'registered' and res.ok
        text = open(path, encoding='utf-8').read()
        assert '"voice-assistant"' in text
        validate(text)          # 注册后仍可解析
        assert 'timeout' in text and '600000' in text

    def test_idempotent(self, tmp_path):
        path = _write_cfg(tmp_path, BASE_CFG)
        ensure_registered(path)
        before = open(path, encoding='utf-8').read()
        res = ensure_registered(path)
        assert res.state == 'already'
        assert open(path, encoding='utf-8').read() == before   # 二次不改文件

    def test_preserves_comments(self, tmp_path):
        text = '{\n  // 用户注释\n  "instructions": ["x"]\n}\n'
        path = _write_cfg(tmp_path, text)
        ensure_registered(path)
        assert '// 用户注释' in open(path, encoding='utf-8').read()

    def test_existing_mcp_block_keeps_other_entries(self, tmp_path):
        text = '{\n  "mcp": {\n    "other": {"type": "local", "enabled": true}\n  }\n}\n'
        path = _write_cfg(tmp_path, text)
        res = ensure_registered(path)
        assert res.state == 'registered'
        text2 = open(path, encoding='utf-8').read()
        validate(text2)
        assert '"other"' in text2 and '"voice-assistant"' in text2

    def test_empty_mcp_block(self, tmp_path):
        path = _write_cfg(tmp_path, '{\n  "mcp": {}\n}\n')
        res = ensure_registered(path)
        assert res.state == 'registered'
        validate(open(path, encoding='utf-8').read())

    def test_missing_config_skips(self, tmp_path):
        res = ensure_registered(str(tmp_path / 'nope.jsonc'))
        assert res.state == 'skipped' and not res.ok
        assert 'OpenCode' in res.detail

    def test_dry_run_writes_nothing(self, tmp_path):
        path = _write_cfg(tmp_path, BASE_CFG)
        res = ensure_registered(path, dry_run=True)
        assert res.ok and 'dry-run' in res.detail
        assert '"voice-assistant"' not in open(path, encoding='utf-8').read()

    def test_backup_created(self, tmp_path):
        path = _write_cfg(tmp_path, BASE_CFG)
        ensure_registered(path)
        baks = [f for f in os.listdir(tmp_path)
                if f.startswith('opencode.jsonc.bak-')]
        assert baks

    def test_entry_points_at_repo_paths(self, tmp_path):
        path = _write_cfg(tmp_path, BASE_CFG)
        ensure_registered(path)
        text = open(path, encoding='utf-8').read()
        root = mcp_register.repo_root()
        assert os.path.join(root, 'vas', 'mcp_server.py') in text


class TestStatus:
    def test_status_transitions(self, tmp_path):
        path = _write_cfg(tmp_path, BASE_CFG)
        st = status(path)
        assert st['exists'] and not st['registered']
        ensure_registered(path)
        assert status(path)['registered']

    def test_status_missing_file(self, tmp_path):
        st = status(str(tmp_path / 'nope.jsonc'))
        assert not st['exists'] and not st['registered']


class TestConfigDiscovery:
    def test_env_override(self, tmp_path, monkeypatch):
        p = str(tmp_path / 'custom.jsonc')
        monkeypatch.setenv('OPENCODE_CONFIG', p)
        assert mcp_register.default_config_path() == p

    def test_prefers_existing_json_over_missing_jsonc(self, tmp_path, monkeypatch):
        base = tmp_path / 'opencode'
        base.mkdir()
        (base / 'opencode.json').write_text('{}', encoding='utf-8')
        monkeypatch.delenv('OPENCODE_CONFIG', raising=False)
        monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
        assert mcp_register.default_config_path().endswith('opencode.json')

    def test_falls_back_to_jsonc_when_none_exist(self, tmp_path, monkeypatch):
        monkeypatch.delenv('OPENCODE_CONFIG', raising=False)
        monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'empty'))
        assert mcp_register.default_config_path().endswith('opencode.jsonc')


class TestScriptWrapper:
    def test_cli_dry_run(self, tmp_path):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script = os.path.join(repo, 'scripts', 'register-opencode-mcp.py')
        cfg = tmp_path / 'oc.jsonc'
        cfg.write_text('{\n}\n', encoding='utf-8')
        r = subprocess.run(
            [sys.executable, script, '--config', str(cfg), '--dry-run'],
            capture_output=True, text=True, timeout=60)
        assert r.returncode == 0
        assert 'voice-assistant' not in cfg.read_text(encoding='utf-8')

    def test_cli_registers(self, tmp_path):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script = os.path.join(repo, 'scripts', 'register-opencode-mcp.py')
        cfg = tmp_path / 'oc.jsonc'
        cfg.write_text('{\n}\n', encoding='utf-8')
        r = subprocess.run(
            [sys.executable, script, '--config', str(cfg)],
            capture_output=True, text=True, timeout=60)
        assert r.returncode == 0
        assert '"voice-assistant"' in cfg.read_text(encoding='utf-8')

    def test_cli_skips_when_no_config(self, tmp_path):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script = os.path.join(repo, 'scripts', 'register-opencode-mcp.py')
        r = subprocess.run(
            [sys.executable, script, '--config', str(tmp_path / 'nope.jsonc')],
            capture_output=True, text=True, timeout=60)
        assert r.returncode == 0        # 跳过不算失败
        assert '⚠️' in r.stdout