"""Harness-level admission control for the approved read-only vLLM API exception."""
from __future__ import annotations

import fcntl
import json
import math
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
KST = timezone(timedelta(hours=9))
STOP_FILE = ROOT / "results/STOP"
RUNTIME = ROOT / "results/vllm_runtime/raw"
MIN_INTERVAL_S = 0.5
GPU_SETTLE_S = 2.0
TIMEOUT_S = 60.0
BUSY_LIMIT_S = 300.0
MAX_PROMPT_TOKENS = 3000
OWNER_WINDOW_OVERRIDE = "owner-approved 2026-10-02"


class VLLMGuardStop(RuntimeError):
    pass


class OutsideNightWindow(VLLMGuardStop):
    pass


def estimate_prompt_tokens(messages) -> int:
    # Conservative fallback requested for dense code/symbol passages. This is
    # an estimate, not a tokenizer measurement; successful usage is logged separately.
    return int(math.ceil(sum(len(m.get("content", "")) + 64 for m in messages) / 2.0))


def gpu_utilization() -> int:
    proc = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=10, check=False)
    if proc.returncode != 0:
        raise VLLMGuardStop("GPU probe failed; admission denied")
    values = [int(line.strip().rstrip(" %")) for line in proc.stdout.splitlines() if line.strip()]
    if not values or any(v < 0 or v > 100 for v in values):
        raise VLLMGuardStop("GPU probe returned invalid utilization")
    return max(values)


class VLLMRequestGuard:
    """One admitted HTTP attempt at a time across project harness processes.

    Every retry passes here. STOP/window are polled during waits and HTTP calls.
    An already admitted request cannot be recalled from the server; on abort the
    worker keeps its lock until transport termination, with a persisted 60s
    cooldown for process exit. No following request is admitted after STOP.
    """
    def __init__(self, run_dir: Path, max_requests: int = 50, force: bool = False,
                 probe: Callable[[], int] = gpu_utilization,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 monotonic: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 runtime_dir: Optional[Path] = None, stop_file: Optional[Path] = None,
                 window_override: Optional[str] = None):
        if window_override is not None and (not force or window_override != OWNER_WINDOW_OVERRIDE):
            raise ValueError("window override requires --force and the explicit owner approval label")
        self.run_dir = run_dir.resolve()
        if (ROOT / "results").resolve() not in self.run_dir.parents:
            raise ValueError("vLLM log must be under results/<run_id>")
        self.runtime = (runtime_dir or RUNTIME).resolve()
        self.stop_file = (stop_file or STOP_FILE).resolve()
        for path in (self.runtime, self.stop_file):
            if ROOT not in path.parents:
                raise ValueError("guard files must be project local")
        if max_requests <= 0:
            raise ValueError("request cap must be positive")
        self.max_requests, self.force, self.probe = max_requests, force, probe
        self.window_override = window_override
        self.now, self.monotonic, self.sleep = now, monotonic, sleep
        self.n_requests = 0
        self.n_tokenization_requests = 0
        self.operation = "generation"
        self.query_id = None
        self._log_lock = threading.Lock()
        self._call_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if force:
            self._log(dict(event="human_force_requested", force=True))

    def _log(self, record):
        record = dict(record, timestamp=self.now().isoformat(), force=self.force,
                      window_override=self.window_override,
                      operation=self.operation, query_id=self.query_id)
        with self._log_lock:
            with (self.run_dir / "llm_calls.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def set_run_dir(self, run_dir):
        """Change only log destination; physical attempt count survives all runs."""
        path = Path(run_dir).resolve()
        if (ROOT / "results").resolve() not in path.parents:
            raise ValueError("vLLM log must be under results/<run_id>")
        path.mkdir(parents=True, exist_ok=True)
        self.run_dir = path
        if self.force:
            self._log(dict(event="human_force_requested", force=True))

    def check(self):
        if self.stop_file.exists():
            raise VLLMGuardStop("results/STOP is present")
        hour = self.now().astimezone(KST).hour
        if not self.force and not (hour >= 22 or hour < 7):
            raise OutsideNightWindow("vLLM is allowed only at 22:00-07:00 KST")

    def retry_sleep(self, seconds):
        deadline = self.monotonic() + seconds
        while True:
            self.check()
            remaining = deadline - self.monotonic()
            if remaining <= 0:
                return
            self.sleep(min(remaining, 0.1))

    def _state(self):
        path = self.runtime / "state.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _write_state(self, state):
        path = self.runtime / "state.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(state))
        temp.replace(path)

    def _update_state(self, **values):
        # The transport worker may finish while its caller records an abort.
        # Merge under a thread lock so completion never discards the cooldown.
        with self._state_lock:
            state = self._state()
            state.update(values)
            self._write_state(state)

    def _acquire(self):
        handle = (self.runtime / "request.lock").open("a+")
        try:
            while True:
                self.check()
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return handle
                except BlockingIOError:
                    self.retry_sleep(0.1)
        except BaseException:
            handle.close()
            raise

    def tokenize(self, operation, payload):
        return self(operation, dict(payload, _cpu_tokenization=True, max_tokens=512))

    def __call__(self, operation, payload):
        while not self._call_lock.acquire(timeout=0.05):
            self.check()
        try:
            self.check()
            limit = payload.get("max_tokens")
            if type(limit) is not int or not 0 < limit <= 512:
                raise VLLMGuardStop("vLLM max_tokens must be 1..512")
            cpu = payload.get("_cpu_tokenization", False)
            estimated = payload.get("_measured_prompt_tokens",
                                    estimate_prompt_tokens(payload["messages"]))
            if type(estimated) is not int or estimated < 0:
                raise VLLMGuardStop("invalid prompt token count")
            if not cpu and estimated > MAX_PROMPT_TOKENS:
                raise VLLMGuardStop("assembled prompt exceeds 3000-token budget")
            handle = self._acquire()
            handed_off = False
            try:
                self.check()
                if (self.n_tokenization_requests >= self.max_requests * 64 if cpu
                        else self.n_requests >= self.max_requests):
                    raise VLLMGuardStop("HTTP attempt cap exhausted")
                state = self._state()
                wall = self.now().timestamp()
                wait = max(state.get("last_start", 0) + MIN_INTERVAL_S,
                           state.get("cooldown_until", 0),
                           0 if cpu else state.get("last_finish", 0) + GPU_SETTLE_S) - wall
                if wait > 0:
                    self.retry_sleep(wait)
                busy_since = None
                usage = None
                while not cpu:
                    self.check()
                    usage = self.probe()  # no experiment request is in flight
                    if type(usage) is not int or not 0 <= usage <= 100:
                        raise VLLMGuardStop("invalid GPU utilization; admission denied")
                    self.check()
                    if usage <= 50:
                        break
                    if busy_since is None:
                        busy_since = self.monotonic()
                    if self.monotonic() - busy_since >= BUSY_LIMIT_S:
                        self._log(dict(event="gpu_busy_abort", gpu_utilization=usage))
                        raise VLLMGuardStop("GPU utilization >50% persisted for five minutes")
                    self._log(dict(event="gpu_busy_wait", gpu_utilization=usage))
                    self.retry_sleep(60)
                self.check()
                if cpu:
                    self.n_tokenization_requests += 1
                else:
                    self.n_requests += 1
                number = self.n_tokenization_requests if cpu else self.n_requests
                event_prefix = "tokenization" if cpu else "request"
                self._write_state(dict(state, last_start=self.now().timestamp(), cooldown_until=0))
                self._log(dict(event=event_prefix + "_started", request_id=number, gpu_utilization=usage,
                               max_tokens=None if cpu else limit,
                               estimated_prompt_tokens=estimate_prompt_tokens(payload["messages"]),
                               measured_prompt_tokens=payload.get("_measured_prompt_tokens"),
                               model=payload["model"]))
                done = threading.Event()
                output = []
                started = self.monotonic()

                def worker():
                    try:
                        value = operation()
                        data, latency = value
                        usage_doc = data.get("usage") or {}
                        self._log(dict(event=event_prefix + "_finished", request_id=number, status="ok",
                                       latency_ms=latency, prompt_tokens=usage_doc.get("prompt_tokens"),
                                       completion_tokens=usage_doc.get("completion_tokens"),
                                       measured_prompt_tokens=data.get("count") if cpu else None))
                        output.append((True, value))
                    except Exception as exc:
                        output.append((False, exc))
                        self._log(dict(event=event_prefix + "_finished", request_id=number, status="error",
                                       error_type=type(exc).__name__, http_status=getattr(exc, "status", None),
                                       latency_ms=(self.monotonic() - started) * 1000))
                    finally:
                        # Persist completion while still owning the cross-process lock.
                        if not cpu:
                            self._update_state(last_finish=self.now().timestamp())
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                        handle.close()
                        done.set()

                handed_off = True
                threading.Thread(target=worker, daemon=True).start()
                try:
                    while not done.wait(0.05):
                        self.check()
                        if self.monotonic() - started >= TIMEOUT_S:
                            raise VLLMGuardStop("vLLM request exceeded 60 seconds")
                    self.check()
                except VLLMGuardStop:
                    self._update_state(last_start=self.now().timestamp(),
                                       cooldown_until=self.now().timestamp() + TIMEOUT_S)
                    self._log(dict(event=event_prefix + "_aborted", request_id=number,
                                   latency_ms=(self.monotonic() - started) * 1000))
                    raise
                success, result = output[0]
                if success:
                    return result
                raise result
            finally:
                if not handed_off:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    handle.close()
        finally:
            self._call_lock.release()
