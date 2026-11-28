import json
import socket
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.eval.opa_server import OPAServer, ROOT
from src.control_plane.pdp import OPAClient, load_policy_config, reference_decision
from tests.eval.test_evaluation import SUBJECT, ENV


class OPATests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=str(ROOT / 'results'), prefix='opa_test_')
        self.folder = Path(self.temp.name)
        self.server = OPAServer(ROOT / 'src/control_plane/policy', self.folder / 'raw')
    def tearDown(self): self.temp.cleanup()
    def test_occupied_port_never_starts_or_reuses_server(self):
        with patch('src.eval.opa_server.subprocess.run', return_value=SimpleNamespace(
            stdout='State Recv-Q Send-Q Local Address:Port Peer\nLISTEN 0 128 0.0.0.0:8181 0.0.0.0:*\n')), \
            patch('src.eval.opa_server.subprocess.Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError, 'occupied'): self.server.start()
            spawn.assert_not_called()
    def test_lifetime_health_config_and_only_owned_process_termination(self):
        proc = Mock(); proc.poll.return_value = None; proc.pid = 123
        response = Mock(); response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False); response.status = 200
        self.server.opener = Mock(); self.server.opener.open.return_value = response
        with patch('src.eval.opa_server.subprocess.run', side_effect=[
             SimpleNamespace(stdout='header\n'),
             SimpleNamespace(stdout='header\nLISTEN 0 128 127.0.0.1:8181 0.0.0.0:* users:(("opa",pid=123,fd=3))\n')]), \
             patch('src.eval.opa_server.subprocess.Popen', return_value=proc) as spawn:
            self.server.start(); self.server.configure({'cross_department_read_up': True}); self.server.close()
        self.assertEqual(spawn.call_count, 1)
        self.assertIn('127.0.0.1:8181', spawn.call_args.args[0])
        proc.terminate.assert_called_once(); proc.wait.assert_called_once(); proc.kill.assert_not_called()
        req = self.server.opener.open.call_args.args[0]
        self.assertEqual(req.get_method(), 'PUT')
        self.assertTrue(json.loads(req.data)['cross_department_read_up'])
        self.assertGreaterEqual(self.server.startup_ms, 0)
    def test_readiness_failure_closes_owned_process(self):
        proc = Mock(); proc.poll.return_value = 1
        with patch('src.eval.opa_server.subprocess.run', return_value=SimpleNamespace(stdout='header\n')), \
             patch('src.eval.opa_server.subprocess.Popen', return_value=proc):
            with self.assertRaisesRegex(RuntimeError, 'readiness'): self.server.start()
        self.assertTrue(self.server.log.closed)
        proc.terminate.assert_not_called()
    def test_real_owned_http_policy_strict_relaxed(self):
        # No vLLM/GPU interaction; only the repository's OPA binary and loopback.
        subprocess.run(['ss', '-tlnp'], capture_output=True, check=True, timeout=10)
        try: probe = socket.socket()
        except PermissionError as exc: self.skipTest('sandbox denies OPA loopback socket: {}'.format(exc))
        probe.close()
        try:
            self.server.start()
            pdp = OPAClient(mode='http', url=self.server.url)
            for mode in (False, True):
                cfg = dict(load_policy_config(), cross_department_read_up=mode)
                self.server.configure(cfg)
                actual = pdp.decide(SUBJECT, ENV)
                expected = reference_decision(SUBJECT, ENV, config=cfg)
                self.assertEqual(actual.constraints, expected.constraints)
                self.assertEqual(actual.engine, 'opa-http')
        finally: self.server.close()


if __name__ == '__main__': unittest.main()
