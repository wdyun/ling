# -*- coding: utf-8 -*-
"""单实例锁、预加载、部署文件测试。"""
import os

from vas.runtime import SingleInstance, preload_models


class TestSingleInstance:
    def test_second_acquire_fails(self, tmp_path):
        path = str(tmp_path / 'assistant.lock')
        a = SingleInstance(path)
        b = SingleInstance(path)
        assert a.acquire()
        try:
            assert not b.acquire()
        finally:
            a.release()
        assert b.acquire()
        b.release()


class TestPreload:
    def test_failure_does_not_raise(self):
        def ok():
            return 'done'

        def bad():
            raise RuntimeError('boom')

        results = preload_models([('ok', ok), ('bad', bad)])
        assert results[0].ok is True
        assert results[0].detail == 'done'
        assert results[1].ok is False
        assert 'boom' in results[1].detail

    def test_empty(self):
        assert preload_models([]) == []


class TestDeployFiles:
    def test_units_have_restart(self):
        root = os.path.dirname(os.path.dirname(__file__))
        for name in ('vas.service', 'vas-mcp.service', 'qwen3-tts.service',
                     'cosyvoice-tts.service', 'qwen3-tts-worker@.service'):
            text = open(os.path.join(root, 'deploy', name),
                        encoding='utf-8').read()
            assert 'ExecStart=' in text
            assert 'Restart=' in text
            assert '[Install]' in text

    def test_worker_script_exists(self):
        root = os.path.dirname(os.path.dirname(__file__))
        for name in ('run_qwen3_worker.sh', 'qwen3_tts_server.py'):
            path = os.path.join(root, 'scripts', name)
            assert os.path.isfile(path)
        assert os.access(os.path.join(root, 'scripts',
                                      'run_qwen3_worker.sh'), os.X_OK)

    def test_bootstrap_script_exists(self):
        root = os.path.dirname(os.path.dirname(__file__))
        path = os.path.join(root, 'scripts', 'bootstrap.sh')
        assert os.path.isfile(path)
        assert os.access(path, os.X_OK)
