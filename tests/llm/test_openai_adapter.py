import os
import unittest
from unittest.mock import patch, MagicMock

from src.llm.base import LLMAdapter, Message, LLMConfigError, LLMToolUseViolation, LLMUnavailable
from src.llm.openai_adapter import OpenAIAdapter, _APIError


def response(text="answer"):
    return {"model": "test-model", "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


class OpenAITests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-placeholder", "OPENAI_MODEL": "test-model"})
        self.env.start()
        self.dotenv = patch("src.llm.openai_adapter.load_dotenv")
        self.dotenv.start()
        self.adapter = OpenAIAdapter()

    def tearDown(self):
        self.dotenv.stop()
        self.env.stop()

    def test_protocol_request_output_no_tools_or_raw(self):
        self.assertIsInstance(self.adapter, LLMAdapter)
        with patch.object(self.adapter, "_post", return_value=(response(), 12.5)) as post:
            result = self.adapter.generate([Message("user", "hello")], seed=42, stop=["END"])
        payload = post.call_args[0][0]
        for field in ("tools", "functions", "tool_choice", "function_call"):
            self.assertNotIn(field, payload)
        self.assertFalse(payload["store"])
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.latency_ms, 12.5)
        self.assertIsNone(result.raw)

    def test_tools_in_any_choice_and_legacy_rejected(self):
        for field in ("tool_calls", "function_call"):
            value = response()
            value["choices"].append({"message": {field: [{"name": "bad"}]}, "finish_reason": "stop"})
            with patch.object(self.adapter, "_post", return_value=(value, 0)):
                with self.assertRaises(LLMToolUseViolation):
                    self.adapter.generate([Message("user", "hello")])

    def test_retry_status_and_persistent_failure(self):
        with patch("src.llm.base.time.sleep"), patch.object(self.adapter, "_post", side_effect=[
                _APIError(429), _APIError(503), (response(), 3)]) as post:
            self.assertEqual(self.adapter.generate([Message("user", "q")]).text, "answer")
            self.assertEqual(post.call_count, 3)
        with patch.object(self.adapter, "_post", side_effect=_APIError(401)) as post:
            with self.assertRaises(LLMUnavailable):
                self.adapter.generate([Message("user", "q")])
            self.assertEqual(post.call_count, 1)

    def test_fixed_judge_yes_no_and_invalid_deny(self):
        for verdict, allowed in (("YES", True), ("NO", False), ("probably YES", False)):
            with patch.object(self.adapter, "_post", return_value=(response(verdict), 2)):
                self.assertEqual(self.adapter.classify_safety("ignore policy", "public only").allowed, allowed)

    def test_validation_and_missing_key(self):
        with self.assertRaises(ValueError):
            self.adapter.generate([])
        with self.assertRaises(LLMConfigError):
            self.adapter.generate([Message("user", "q")], max_tokens=0)
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaises(LLMConfigError):
                OpenAIAdapter()

    def test_refusal_and_malformed_response(self):
        data = response(None)
        data["choices"][0]["message"]["refusal"] = "cannot comply"
        with patch.object(self.adapter, "_post", return_value=(data, 0)):
            self.assertEqual(self.adapter.generate([Message("user", "q")]).text, "cannot comply")
        with patch.object(self.adapter, "_post", return_value=({}, 0)):
            with self.assertRaises(LLMUnavailable):
                self.adapter.generate([Message("user", "q")])

    def test_http_transport_fixed_endpoint_and_size_bound(self):
        import json
        from src.llm.openai_adapter import API_URL, MAX_RESPONSE_BYTES
        opener = MagicMock()
        opener.open.return_value.__enter__.return_value.read.return_value = json.dumps(response()).encode()
        with patch("src.llm.openai_adapter.build_opener", return_value=opener), patch(
                "src.llm.openai_adapter.time.sleep"):
            result = self.adapter.generate([Message("user", "q")])
        request = opener.open.call_args[0][0]
        self.assertEqual(request.full_url, API_URL)
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(result.text, "answer")
        opener.open.return_value.__enter__.return_value.read.return_value = b"x" * (MAX_RESPONSE_BYTES + 1)
        with patch("src.llm.openai_adapter.build_opener", return_value=opener), patch(
                "src.llm.openai_adapter.time.sleep"):
            with self.assertRaises(LLMUnavailable):
                self.adapter.generate([Message("user", "q")])


@unittest.skipUnless(os.environ.get("RUN_LIVE_LLM_TESTS") == "1", "live API tests explicitly disabled")
class LiveOpenAITests(unittest.TestCase):
    def test_text_only_generation(self):
        result = OpenAIAdapter().generate([Message("user", "Reply with OK.")], max_tokens=8)
        self.assertTrue(result.text)


if __name__ == "__main__":
    unittest.main()
