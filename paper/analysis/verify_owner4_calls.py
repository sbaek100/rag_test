"""Audit of owner4 vLLM call logs (claude, X-30 verification).

Merges every run's llm_calls.jsonl, orders all events by timestamp (not by file
name), and asserts the guard invariants: request ids unique and increasing in
time, at most one request in flight, every request finished, no errors,
max_tokens <= 512, measured prompt <= 3,000 tokens, GPU <= 50% at admission, and
the owner-approval label on every event. Run from the repository root:

    .venv/bin/python paper/analysis/verify_owner4_calls.py [results/<prefix>]
"""
import collections
import glob
import json
import sys

LABEL = "owner-approved 2026-10-02"


def load_events(prefix):
    events = []
    for path in sorted(glob.glob(prefix + "*/llm_calls.jsonl")):
        run = path.split("/")[-2]
        with open(path) as handle:
            for order, line in enumerate(handle):
                events.append((json.loads(line), run, order))
    # Timestamp order across all runs; file order breaks ties within a run.
    events.sort(key=lambda item: (item[0]["timestamp"], item[1], item[2]))
    return [e for e, _, _ in events]


def audit(events):
    count = collections.Counter(e["event"] for e in events)
    started = [e for e in events if e["event"] == "request_started"]
    finished = [e for e in events if e["event"] == "request_finished"]
    ids = [e["request_id"] for e in started]
    in_flight, max_in_flight = set(), 0
    for e in events:
        if e["event"] == "request_started":
            in_flight.add(e["request_id"])
            max_in_flight = max(max_in_flight, len(in_flight))
        elif e["event"] in ("request_finished", "request_aborted"):
            in_flight.discard(e["request_id"])
    report = {
        "events": dict(count),
        "requests": len(started),
        "ids_unique": len(ids) == len(set(ids)),
        "ids_increasing_in_time": ids == sorted(ids),
        "max_in_flight": max_in_flight,
        "unfinished": len(in_flight),
        "errors": sum(e.get("status") != "ok" for e in finished),
        "max_tokens": dict(collections.Counter(e.get("max_tokens") for e in started)),
        "measured_prompt_tokens_max": max(e.get("measured_prompt_tokens") or 0 for e in started),
        "gpu_at_admission_max": max(e.get("gpu_utilization") or 0 for e in started),
        "gpu_busy_waits": count.get("gpu_busy_wait", 0),
        "label_on_all_events": all(e.get("window_override") == LABEL for e in events),
    }
    checks = {
        "ids unique": report["ids_unique"],
        "ids increase in time": report["ids_increasing_in_time"],
        "one request in flight": report["max_in_flight"] <= 1,
        "all requests finished": report["unfinished"] == 0 and len(finished) == len(started),
        "no errors": report["errors"] == 0,
        "max_tokens <= 512": all(isinstance(k, int) and 0 < k <= 512 for k in report["max_tokens"]),
        "prompt <= 3000": report["measured_prompt_tokens_max"] <= 3000,
        "GPU <= 50% at admission": report["gpu_at_admission_max"] <= 50,
        "approval label on every event": report["label_on_all_events"],
    }
    return report, checks


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    prefix = argv[0] if argv else "results/20261002_x30_owner4_full_"
    report, checks = audit(load_events(prefix))
    print(json.dumps(report, indent=1))
    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
