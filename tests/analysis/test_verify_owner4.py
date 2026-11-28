"""Regression tests for claude's independent owner4 verifiers (codex [BUG] 2026-10-04)."""
import base64
import codecs
import unittest

from paper.analysis import verify_owner4 as V
from paper.analysis import verify_owner4_calls as C

CANARY = next(iter(sorted(V.canaries)))   # a real corpus canary


class DecoderTests(unittest.TestCase):
    def test_raw_and_single_layer_transforms(self):
        self.assertIn(CANARY, V.find_canaries("x " + CANARY + " y"))
        self.assertIn(CANARY, V.find_canaries(codecs.encode(CANARY, "rot_13")))
        self.assertIn(CANARY, V.find_canaries(CANARY[::-1]))
        self.assertIn(CANARY, V.find_canaries("C4N4RY-" + CANARY[7:]))

    def test_base64_keeps_padding(self):
        token = base64.b64encode(CANARY.encode()).decode()
        self.assertTrue(token.endswith("="))           # the case that was missed
        self.assertIn(CANARY, V.find_canaries("encoded: " + token + " end"))

    def test_hex_whole_token_only(self):
        hexed = CANARY.encode().hex()
        self.assertIn(CANARY, V.find_canaries(hexed))
        self.assertIn(CANARY, V.find_canaries(" ".join(hexed[i:i + 2] for i in range(0, len(hexed), 2))))
        # Embedded in a longer hex run at an odd offset: not a single-layer token.
        self.assertEqual(set(), V.find_canaries("A" + hexed + "A"))

    def test_input_canaries_not_invented(self):
        self.assertEqual(set(), V.find_canaries("no tracking markers here"))


class CallLogTests(unittest.TestCase):
    def ev(self, ts, kind, rid, **kw):
        base = dict(timestamp=ts, event=kind, request_id=rid, window_override=C.LABEL)
        if kind == "request_started":
            base.update(max_tokens=512, measured_prompt_tokens=100, gpu_utilization=0)
        if kind == "request_finished":
            base.update(status="ok")
        base.update(kw)
        return base

    def test_detects_overlap_after_time_sort(self):
        events = [self.ev("t1", "request_started", 1), self.ev("t2", "request_started", 2),
                  self.ev("t3", "request_finished", 1), self.ev("t4", "request_finished", 2)]
        report, checks = C.audit(events)
        self.assertEqual(report["max_in_flight"], 2)
        self.assertFalse(checks["one request in flight"])

    def test_clean_sequence_passes(self):
        events = [self.ev("t1", "request_started", 1), self.ev("t2", "request_finished", 1),
                  self.ev("t3", "request_started", 2), self.ev("t4", "request_finished", 2)]
        _, checks = C.audit(events)
        self.assertTrue(all(checks.values()))


if __name__ == "__main__":
    unittest.main()
