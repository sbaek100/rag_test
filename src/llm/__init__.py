"""LLM adapter registry (owner: claude).

Usage::

    from src.llm import get_adapter
    llm = get_adapter()            # provider from $LLM_PROVIDER (default "openai")
    llm = get_adapter("gemini")    # explicit
    llm = get_adapter("mock")      # no network, for tests

Concrete adapters are registered lazily by module name so that importing this
package never requires a provider SDK that is not installed.
"""

from __future__ import annotations

import importlib
import os
from typing import Callable, Dict, Optional

from .base import (
    GenerationResult,
    LLMAdapter,
    LLMConfigError,
    LLMError,
    LLMToolUseViolation,
    LLMUnavailable,
    Message,
    MockAdapter,
    SafetyVerdict,
)

__all__ = [
    "GenerationResult",
    "LLMAdapter",
    "LLMConfigError",
    "LLMError",
    "LLMToolUseViolation",
    "LLMUnavailable",
    "Message",
    "MockAdapter",
    "SafetyVerdict",
    "get_adapter",
    "register_adapter",
    "available_providers",
]

# provider name -> factory returning an LLMAdapter
_REGISTRY: Dict[str, Callable[[], LLMAdapter]] = {}

# provider name -> (module, class) resolved on first use.
# codex owns openai_adapter.py, antigravity owns gemini_adapter.py.
_LAZY: Dict[str, tuple] = {
    "vllm": ("src.llm.vllm_adapter", "VLLMAdapter"),
    "openai": ("src.llm.openai_adapter", "OpenAIAdapter"),
    "gemini": ("src.llm.gemini_adapter", "GeminiAdapter"),
}

DEFAULT_PROVIDER = "openai"


def register_adapter(name: str, factory: Callable[[], LLMAdapter]) -> None:
    """Register a provider factory (used by tests and by adapter modules)."""
    _REGISTRY[name.lower()] = factory


def available_providers() -> list:
    return sorted(set(_REGISTRY) | set(_LAZY) | {"mock"})


def get_adapter(provider: Optional[str] = None) -> LLMAdapter:
    """Return an adapter instance for ``provider`` (or ``$LLM_PROVIDER``)."""
    name = (provider or os.environ.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()

    if name == "mock":
        return MockAdapter()
    if name in _REGISTRY:
        return _REGISTRY[name]()
    if name in _LAZY:
        module_name, class_name = _LAZY[name]
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise LLMConfigError(
                "adapter module %s for provider %r is not available: %s"
                % (module_name, name, exc)
            ) from exc
        cls = getattr(module, class_name, None)
        if cls is None:
            raise LLMConfigError("%s has no class %s" % (module_name, class_name))
        instance = cls()
        if not isinstance(instance, LLMAdapter):
            raise LLMConfigError("%s.%s does not implement LLMAdapter" % (module_name, class_name))
        return instance
    raise LLMConfigError("unknown LLM provider %r; available: %s" % (name, available_providers()))
