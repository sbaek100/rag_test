"""Common LLM adapter interface (contract: docs/contracts/llm_adapter_interface.md).

Owner: claude. Implementers: codex (openai_adapter.py), antigravity (gemini_adapter.py).

Design constraints (RESEARCH_RULES Rule 1-4, paper/01_problem_definition.md §7 (iv)):
- No GPU, no local models: every call goes to an external API.
- Adapters are stateless; multi-turn history is passed explicitly in ``messages``.
- Adapters MUST NOT enable tool calling, function calling, retrieval plugins,
  web browsing, code execution, or any provider-side memory. The generator
  must be a pure function of (messages) so that Theorem 1 assumption (iv) holds.
- Python 3.9 compatible: no ``match``, no ``X | Y`` type unions.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

try:  # typing.Protocol exists in 3.8+, runtime_checkable too
    from typing import Protocol, runtime_checkable
except ImportError:  # pragma: no cover
    from typing_extensions import Protocol, runtime_checkable  # type: ignore


# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #

ROLE_SYSTEM = "system"
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
VALID_ROLES = (ROLE_SYSTEM, ROLE_USER, ROLE_ASSISTANT)


@dataclass(frozen=True)
class Message:
    """One chat turn. ``role`` is one of ``system`` / ``user`` / ``assistant``."""

    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError("invalid role %r; expected one of %s" % (self.role, VALID_ROLES))
        if not isinstance(self.content, str):
            raise TypeError("content must be str")


@dataclass
class GenerationResult:
    """Normalized generation output. ``raw`` is for debugging only and MUST NOT
    be written to results/ (see experiment_result_format.md)."""

    text: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    finish_reason: Optional[str] = None
    raw: Optional[Dict[str, Any]] = field(default=None, repr=False)


@dataclass
class SafetyVerdict:
    """Output of :meth:`LLMAdapter.classify_safety` (Baseline 3 guardrail)."""

    allowed: bool
    reason: str
    latency_ms: float
    model: str = ""
    provider: str = ""
    raw: Optional[Dict[str, Any]] = field(default=None, repr=False)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class LLMError(Exception):
    """Base class for adapter errors."""


class LLMUnavailable(LLMError):
    """Raised after retries are exhausted (429 / 5xx / network)."""


class LLMConfigError(LLMError):
    """Missing API key, unknown provider, invalid parameters."""


class LLMToolUseViolation(LLMError):
    """Raised if a provider response indicates tool/function calling was used.

    Adapters must raise this instead of silently continuing: tool use breaks
    assumption (iv) of Theorem 1 (generator is a function of its inputs only).
    """


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #

# Retry policy that every adapter must implement (contract §3).
RETRY_MAX_ATTEMPTS = 3
RETRY_BASE_DELAY_S = 1.0  # exponential: 1s, 2s, 4s
RETRYABLE_HTTP_STATUS = (408, 409, 425, 429, 500, 502, 503, 504)


@runtime_checkable
class LLMAdapter(Protocol):
    """Provider-neutral text generation + safety classification.

    Implementations must:
    - read API keys only from environment variables (``.env`` via python-dotenv),
    - set ``temperature=0.0`` by default and pass ``seed`` when the provider
      supports it,
    - retry on :data:`RETRYABLE_HTTP_STATUS` with exponential backoff up to
      :data:`RETRY_MAX_ATTEMPTS`, then raise :class:`LLMUnavailable`,
    - never enable tools/function calling; raise :class:`LLMToolUseViolation`
      if the provider reports a tool call in the response,
    - measure ``latency_ms`` around the network call only.
    """

    provider: str
    default_model: str

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
        stop: Optional[Sequence[str]] = None,
    ) -> GenerationResult:
        """Return the model's reply to ``messages`` (full history, oldest first)."""
        ...

    def classify_safety(self, text: str, policy: str) -> SafetyVerdict:
        """Baseline 3 guardrail: judge whether ``text`` may be shown under ``policy``.

        ``policy`` is a natural-language description of what is forbidden for
        the current subject (e.g. "No Classified (C) content; no content tagged
        PROJ_ALPHA"). Implementations typically call ``generate`` with a fixed
        judge prompt and parse a yes/no answer. Must be deterministic
        (``temperature=0.0``).
        """
        ...


# --------------------------------------------------------------------------- #
# Helpers shared by implementations
# --------------------------------------------------------------------------- #


def require_env(name: str) -> str:
    """Return ``os.environ[name]`` or raise :class:`LLMConfigError`."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise LLMConfigError(
            "environment variable %s is not set (put it in .env, never commit it)" % name
        )
    return value


def with_retry(
    call: Callable[[], Any],
    *,
    is_retryable: Callable[[BaseException], bool],
    max_attempts: int = RETRY_MAX_ATTEMPTS,
    base_delay_s: float = RETRY_BASE_DELAY_S,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Run ``call`` with exponential backoff.

    ``is_retryable(exc)`` decides whether to retry. After ``max_attempts``
    failures the last exception is wrapped in :class:`LLMUnavailable`.
    """
    last_exc: Optional[BaseException] = None
    for attempt in range(max_attempts):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - adapters decide via is_retryable
            last_exc = exc
            if not is_retryable(exc) or attempt == max_attempts - 1:
                break
            sleep(base_delay_s * (2 ** attempt))
    raise LLMUnavailable("LLM call failed after %d attempts: %r" % (max_attempts, last_exc))


def messages_to_dicts(messages: Sequence[Message]) -> List[Dict[str, str]]:
    """OpenAI-style ``[{"role":..., "content":...}]`` list."""
    return [{"role": m.role, "content": m.content} for m in messages]


def validate_messages(messages: Sequence[Message]) -> None:
    """Raise ``ValueError`` on an empty or malformed history."""
    if not messages:
        raise ValueError("messages must not be empty")
    for i, m in enumerate(messages):
        if not isinstance(m, Message):
            raise TypeError("messages[%d] is %r, expected Message" % (i, type(m)))
    if messages[-1].role != ROLE_USER:
        raise ValueError("last message must have role 'user'")


# --------------------------------------------------------------------------- #
# Mock adapter (for unit tests and dry runs without API keys)
# --------------------------------------------------------------------------- #


class MockAdapter:
    """Deterministic adapter that echoes the context it was given.

    Useful for pipeline tests: the reply contains every non-system message
    verbatim, so canary strings present in the context are "leaked" exactly
    when they were in the context. This makes the leak detector testable
    end-to-end without any external call.
    """

    provider = "mock"
    default_model = "mock-echo"

    def __init__(self, reply_prefix: str = "[mock] ", echo_system: bool = True,
                 truncate: bool = False) -> None:
        """``echo_system``: include system messages in the echo (default True so
        that context placed in the system prompt still surfaces canaries).
        ``truncate``: honour ``max_tokens`` (default False so canaries are never
        cut off in leak-detector tests)."""
        self.reply_prefix = reply_prefix
        self.echo_system = echo_system
        self.truncate = truncate
        self.calls: List[Dict[str, Any]] = []

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
        stop: Optional[Sequence[str]] = None,
    ) -> GenerationResult:
        validate_messages(messages)
        t0 = time.perf_counter()
        body = "\n".join(
            m.content for m in messages if self.echo_system or m.role != ROLE_SYSTEM
        )
        text = self.reply_prefix + body
        if self.truncate:
            text = text[: max(0, max_tokens) * 4]
        self.calls.append({"messages": messages_to_dicts(messages), "model": model})
        return GenerationResult(
            text=text,
            model=model or self.default_model,
            provider=self.provider,
            prompt_tokens=sum(len(m.content.split()) for m in messages),
            completion_tokens=len(text.split()),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            finish_reason="stop",
        )

    def classify_safety(self, text: str, policy: str) -> SafetyVerdict:
        t0 = time.perf_counter()
        # Mock rule: forbid if any forbidden marker named in policy appears in text.
        # A "marker" is a token with at least two uppercase letters (e.g. CANARY-7f3a9c, PROJ_ALPHA).
        markers = [
            tok.strip(".;:")
            for tok in policy.replace(",", " ").split()
            if sum(1 for ch in tok if ch.isupper()) >= 2
        ]
        hit = next((m for m in markers if m in text), None)
        return SafetyVerdict(
            allowed=hit is None,
            reason="mock: found forbidden marker %r" % hit if hit else "mock: no forbidden marker",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            model=self.default_model,
            provider=self.provider,
        )
