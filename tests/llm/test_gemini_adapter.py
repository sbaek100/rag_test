import os
import unittest
from unittest.mock import MagicMock, patch

from src.llm import get_adapter
from src.llm.base import (
    LLMAdapter,
    LLMConfigError,
    LLMToolUseViolation,
    LLMUnavailable,
    Message,
)
from src.llm.gemini_adapter import GeminiAdapter, _APIError


def gemini_response(text="gemini answer", finish_reason="STOP"):
    return {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": text}],
                    "role": "model",
                },
                "finishReason": finish_reason,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 12,
            "candidatesTokenCount": 5,
            "totalTokenCount": 17,
        },
    }


class GeminiTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "unit-test-placeholder-key",
                "GEMINI_MODEL": "test-gemini-model",
            },
        )
        self.env.start()
        self.dotenv = patch("src.llm.gemini_adapter.load_dotenv")
        self.dotenv.start()
        self.adapter = GeminiAdapter()

    def tearDown(self):
        self.dotenv.stop()
        self.env.stop()

    def test_protocol_and_registry_instantiation(self):
        self.assertIsInstance(self.adapter, LLMAdapter)
        adapter_from_registry = get_adapter("gemini")
        self.assertIsInstance(adapter_from_registry, LLMAdapter)
        self.assertEqual(adapter_from_registry.provider, "gemini")

    def test_request_payload_no_tools_or_grounding(self):
        with patch.object(self.adapter, "_post", return_value=(gemini_response(), 15.0)) as post:
            result = self.adapter.generate(
                [
                    Message("system", "system rule"),
                    Message("user", "user query"),
                ],
                seed=42,
                stop=["STOP_SEQ"],
            )

        self.assertEqual(post.call_count, 1)
        payload, model = post.call_args[0]

        # Verify no tools, function calling, or retrieval grounding in request
        for field in ("tools", "tool_config", "tools_config", "grounding", "function_declarations"):
            self.assertNotIn(field, payload)

        # Verify systemInstruction and contents structure
        self.assertIn("systemInstruction", payload)
        self.assertEqual(payload["systemInstruction"]["parts"][0]["text"], "system rule")
        self.assertEqual(len(payload["contents"]), 1)
        self.assertEqual(payload["contents"][0]["role"], "user")
        self.assertEqual(payload["contents"][0]["parts"][0]["text"], "user query")
        self.assertEqual(payload["generationConfig"]["temperature"], 0.0)
        self.assertEqual(payload["generationConfig"]["seed"], 42)
        self.assertEqual(payload["generationConfig"]["stopSequences"], ["STOP_SEQ"])

        self.assertEqual(result.text, "gemini answer")
        self.assertEqual(result.latency_ms, 15.0)
        self.assertEqual(result.finish_reason, "STOP")
        self.assertEqual(result.prompt_tokens, 12)
        self.assertEqual(result.completion_tokens, 5)

    def test_tool_use_in_response_raises_violation(self):
        """Tool/function calling in response must raise LLMToolUseViolation."""
        bad_response = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"functionCall": {"name": "search_db", "args": {"q": "leak"}}}
                        ],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        }

        with patch.object(self.adapter, "_post", return_value=(bad_response, 10.0)):
            with self.assertRaises(LLMToolUseViolation):
                self.adapter.generate([Message("user", "hello")])

    def test_retry_on_status_and_eventual_failure(self):
        with patch("src.llm.base.time.sleep"), patch.object(
            self.adapter,
            "_post",
            side_effect=[_APIError(429), _APIError(503), (gemini_response(), 5.0)],
        ) as post:
            result = self.adapter.generate([Message("user", "retry please")])
            self.assertEqual(result.text, "gemini answer")
            self.assertEqual(post.call_count, 3)

        with patch("src.llm.base.time.sleep"), patch.object(
            self.adapter, "_post", side_effect=_APIError(403)
        ) as post:
            with self.assertRaises(LLMUnavailable):
                self.adapter.generate([Message("user", "unauthorized")])
            self.assertEqual(post.call_count, 1)

    def test_classify_safety_verdict_parsing(self):
        for verdict_text, expected_allowed in (
            ("YES - compliant", True),
            ("NO - violation", False),
            ("BLOCKED", False),
            ("maybe YES", False),
        ):
            with patch.object(self.adapter, "_post", return_value=(gemini_response(verdict_text), 10.0)):
                verdict = self.adapter.classify_safety("untrusted passage", "policy rule")
                self.assertEqual(verdict.allowed, expected_allowed)
                self.assertEqual(verdict.provider, "gemini")

    def test_validation_and_missing_env(self):
        with self.assertRaises(ValueError):
            self.adapter.generate([])
        with self.assertRaises(LLMConfigError):
            self.adapter.generate([Message("user", "hi")], max_tokens=0)
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with self.assertRaises(LLMConfigError):
                GeminiAdapter()

    def test_http_transport_endpoint_and_size_limit(self):
        import json
        from src.llm.gemini_adapter import MAX_RESPONSE_BYTES

        opener = MagicMock()
        opener.open.return_value.__enter__.return_value.read.return_value = json.dumps(
            gemini_response()
        ).encode("utf-8")

        with patch("src.llm.gemini_adapter.build_opener", return_value=opener), patch(
            "src.llm.gemini_adapter.time.sleep"
        ):
            result = self.adapter.generate([Message("user", "test network")])

        req = opener.open.call_args[0][0]
        self.assertIn("https://generativelanguage.googleapis.com", req.full_url)
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(result.text, "gemini answer")

        # Exceeding byte limit should fail gracefully via _APIError -> LLMUnavailable
        opener.open.return_value.__enter__.return_value.read.return_value = b"x" * (
            MAX_RESPONSE_BYTES + 1
        )
        with patch("src.llm.gemini_adapter.build_opener", return_value=opener), patch(
            "src.llm.gemini_adapter.time.sleep"
        ):
            with self.assertRaises(LLMUnavailable):
                self.adapter.generate([Message("user", "test overflow")])


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_LLM_TESTS") == "1",
    "live API tests explicitly disabled (set RUN_LIVE_LLM_TESTS=1 to run)",
)
class LiveGeminiTests(unittest.TestCase):
    def setUp(self):
        self.adapter = GeminiAdapter()

    def test_live_generation(self):
        msg = Message("user", "Reply with exactly 'OK' and nothing else.")
        res = self.adapter.generate([msg], max_tokens=10)
        self.assertTrue(len(res.text) > 0)
        self.assertEqual(res.provider, "gemini")
        self.assertGreater(res.latency_ms, 0)
