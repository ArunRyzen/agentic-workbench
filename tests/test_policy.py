"""Policies: scripted sequencing, the offline heuristic's routing, and GeminiPolicy (mocked)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from agentic_workbench.config import Settings
from agentic_workbench.errors import PolicyError
from agentic_workbench.factory import build_policy
from agentic_workbench.models import Step, ToolCall, ToolResult
from agentic_workbench.policy import AnthropicPolicy, GeminiPolicy, HeuristicPolicy, ScriptedPolicy
from agentic_workbench.tools import default_registry
from tests.conftest import calc, finish


def test_scripted_policy_returns_in_order_then_finishes() -> None:
    policy = ScriptedPolicy([calc("1+1"), finish("done")])
    assert not policy.decide("t", []).is_final  # first: tool call
    assert policy.decide("t", [Step()]).finish == "done"  # second: finish
    assert policy.decide("t", [Step(), Step()]).is_final  # exhausted → finishes


def test_heuristic_routes_math_to_calculator() -> None:
    decision = HeuristicPolicy().decide("please calculate 3 * 4", [])
    assert decision.tool_calls[0].name == "calculator"
    assert decision.tool_calls[0].args == {"expression": "3 * 4"}


def test_heuristic_extracts_expression_from_a_question() -> None:
    decision = HeuristicPolicy().decide("what is 12 * (3 + 4)?", [])
    assert decision.tool_calls[0].name == "calculator"
    assert decision.tool_calls[0].args == {"expression": "12 * (3 + 4)"}


def test_heuristic_defaults_to_knowledge_search() -> None:
    decision = HeuristicPolicy().decide("explain langgraph", [])
    assert decision.tool_calls[0].name == "knowledge_search"


# ---------------------------------------------------------------------------
# GeminiPolicy — fully offline: the Gemini client is replaced by a fake.
# ---------------------------------------------------------------------------


def _gemini_response(parts: list[Any]) -> Any:
    """Build the minimal response shape GeminiPolicy reads: candidates[0].content.parts."""
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))])


def _function_call_part(name: str, args: dict, call_id: str | None = None) -> Any:
    return SimpleNamespace(function_call=SimpleNamespace(id=call_id, name=name, args=args))


def _text_part(text: str) -> Any:
    return SimpleNamespace(function_call=None, text=text)


def _patch_gemini(monkeypatch: pytest.MonkeyPatch, outcome: Any) -> dict:
    """Swap `genai.Client` for a fake; returns a dict capturing what the policy sent."""
    import google.genai as genai

    sent: dict = {}

    class FakeModels:
        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            sent.update(model=model, contents=contents, config=config)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class FakeClient:
        def __init__(self, api_key: str | None = None) -> None:
            sent["api_key"] = api_key
            self.models = FakeModels()

    monkeypatch.setattr(genai, "Client", FakeClient)
    return sent


def _gemini_policy() -> GeminiPolicy:
    return GeminiPolicy(registry=default_registry(), model="gemini-2.5-flash", api_key="test-key")


def test_gemini_maps_function_calls_to_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_gemini(
        monkeypatch, _gemini_response([_function_call_part("calculator", {"expression": "1+1"})])
    )
    decision = _gemini_policy().decide("what is 1+1?", [])
    assert not decision.is_final
    assert decision.tool_calls[0].name == "calculator"
    assert decision.tool_calls[0].args == {"expression": "1+1"}
    assert decision.tool_calls[0].id  # ids are invented when Gemini omits them


def test_gemini_text_reply_becomes_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_gemini(monkeypatch, _gemini_response([_text_part("The answer is 2.")]))
    decision = _gemini_policy().decide("what is 1+1?", [])
    assert decision.is_final
    assert decision.finish == "The answer is 2."


def test_gemini_declares_tools_and_disables_auto_calling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _patch_gemini(monkeypatch, _gemini_response([_text_part("hi")]))
    _gemini_policy().decide("hello", [])
    assert sent["model"] == "gemini-2.5-flash"
    assert sent["api_key"] == "test-key"
    config = sent["config"]
    # The agent loop must stay in charge of executing tools — auto-calling is off.
    assert config.automatic_function_calling is not None
    assert config.automatic_function_calling.disable is True
    declared = [d.name for d in config.tools[0].function_declarations]
    assert "calculator" in declared


def test_gemini_replays_history_as_function_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _patch_gemini(monkeypatch, _gemini_response([_text_part("2")]))
    history = [
        Step(
            tool_calls=[ToolCall(id="c0", name="calculator", args={"expression": "1+1"})],
            results=[ToolResult(id="c0", name="calculator", output="2.0")],
        )
    ]
    _gemini_policy().decide("what is 1+1?", history)
    contents = sent["contents"]
    assert len(contents) == 3  # task, model's function_call turn, our function_response turn
    assert contents[1].role == "model"
    assert contents[1].parts[0].function_call.name == "calculator"
    assert contents[2].parts[0].function_response.name == "calculator"
    assert contents[2].parts[0].function_response.response == {"result": "2.0"}


def test_gemini_api_error_becomes_policy_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.genai import errors as genai_errors

    _patch_gemini(monkeypatch, genai_errors.APIError(500, {"error": {"message": "boom"}}))
    with pytest.raises(PolicyError, match="Gemini request failed"):
        _gemini_policy().decide("hello", [])


# ---------------------------------------------------------------------------
# Policy selection (factory)
# ---------------------------------------------------------------------------


def _settings(**overrides: Any) -> Settings:
    """Settings isolated from the developer's real `.env` / environment."""
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_factory_prefers_gemini_when_key_is_set() -> None:
    settings = _settings(policy="auto", gemini_api_key="g-key", anthropic_api_key="a-key")
    assert isinstance(build_policy(settings, default_registry()), GeminiPolicy)


def test_factory_uses_anthropic_when_only_that_key_is_set() -> None:
    settings = _settings(policy="auto", gemini_api_key=None, anthropic_api_key="a-key")
    assert isinstance(build_policy(settings, default_registry()), AnthropicPolicy)


def test_factory_falls_back_to_heuristic_without_keys() -> None:
    settings = _settings(policy="auto", gemini_api_key=None, anthropic_api_key=None)
    assert isinstance(build_policy(settings, default_registry()), HeuristicPolicy)
