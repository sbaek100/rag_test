"""Lifetime of a harness-owned OPA HTTP process; never reuse another server."""
import json
import subprocess
import time
from pathlib import Path
from urllib.request import Request, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[2]


class OPAServer:
    def __init__(self, policy_dir, log_dir, port=8181):
        self.policy_dir, self.log_dir = Path(policy_dir).resolve(), Path(log_dir).resolve()
        if any(ROOT not in p.parents for p in (self.policy_dir, self.log_dir)):
            raise ValueError("OPA paths must be project local")
        if port in (80, 443, 8080, 5432, 6379, 8000, 9443, 9445) or not 1024 <= port <= 65535:
            raise ValueError("unsafe OPA port")
        self.port = port
        self.url = "http://127.0.0.1:{}".format(port)
        self.process = self.log = None
        self.opener = build_opener(ProxyHandler({}))

    def start(self):
        listing = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True,
                                 check=True, timeout=10).stdout
        for line in listing.splitlines()[1:]:
            fields = line.split()
            if len(fields) >= 4 and fields[3].rsplit(":", 1)[-1] == str(self.port):
                raise RuntimeError("OPA port already occupied; refusing to reuse it")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log = (self.log_dir / "opa-server.log").open("wb")
        started = time.monotonic()
        try:
            self.process = subprocess.Popen(
                [str(ROOT / "bin/opa"), "run", "--server", "--addr", "127.0.0.1:{}".format(self.port),
                 str(self.policy_dir / "n2sf.rego"), str(self.policy_dir / "data.json")],
                cwd=str(ROOT), stdout=self.log, stderr=subprocess.STDOUT)
            while time.monotonic() - started < 10:
                if self.process.poll() is not None:
                    raise RuntimeError("owned OPA server exited before readiness")
                listeners = subprocess.run(["ss", "-tlnp"], capture_output=True,
                                           text=True, check=True, timeout=2).stdout
                owned = any(len(line.split()) >= 4
                            and line.split()[3].rsplit(":", 1)[-1] == str(self.port)
                            and "pid={},".format(self.process.pid) in line
                            for line in listeners.splitlines()[1:])
                if not owned:
                    time.sleep(0.05)
                    continue
                try:
                    with self.opener.open(self.url + "/health", timeout=0.5) as response:
                        if response.status == 200:
                            self.startup_ms = (time.monotonic() - started) * 1000
                            return self
                except OSError:
                    pass
                time.sleep(0.05)
            raise RuntimeError("owned OPA readiness timeout")
        except BaseException:
            self.close()
            raise

    def configure(self, config):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("owned OPA server is not running")
        # Only our process; updates occur between sequential stages, never in flight.
        req = Request(self.url + "/v1/data/config", method="PUT",
                      data=json.dumps(config).encode(), headers={"Content-Type": "application/json"})
        with self.opener.open(req, timeout=10) as response:
            response.read()

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        if self.log is not None:
            self.log.close()
