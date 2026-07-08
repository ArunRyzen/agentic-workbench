"""Test helpers: the standard registry and a builder for scripted tool calls."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from agentic_workbench.debuglog import debug_enabled
from agentic_workbench.models import Decision, ToolCall
from agentic_workbench.tools import ToolRegistry, default_registry


@pytest.fixture(autouse=True)
def _quiet_llm_debug(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep every test hermetic: pin `LLM_DEBUG=0` and reset the cached switch.

    A developer's real `.env` (or shell) may say `LLM_DEBUG=1`; because the real env var
    always beats the `.env` file, pinning it to "0" here guarantees silence unless a test
    explicitly sets "1" (or delenv's it to exercise the `.env` fallback). `debug_enabled`
    is `lru_cache`d, so we clear the cache before and after each test too.
    """
    monkeypatch.setenv("LLM_DEBUG", "0")
    debug_enabled.cache_clear()
    yield
    debug_enabled.cache_clear()


@pytest.fixture
def registry() -> ToolRegistry:
    return default_registry()


def calc(expr: str, cid: str = "c0") -> Decision:
    return Decision(tool_calls=[ToolCall(id=cid, name="calculator", args={"expression": expr})])


def finish(text: str) -> Decision:
    return Decision(finish=text)
