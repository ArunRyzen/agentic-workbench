"""The decision policy — the agent's "brain".

A `Policy` looks at the task and what's happened so far and decides the next step: finish, or call
tools. Separating it from the loop means the *same* loop runs deterministically in tests (with a
`ScriptedPolicy`), offline for demos (`HeuristicPolicy`), or for real (`GeminiPolicy` /
`AnthropicPolicy`, which use each provider's native tool-calling). This is the seam that makes
agents testable without spending tokens — and lets you swap LLM providers without touching the
loop, the tools, or the graph.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Protocol, cast

from agentic_workbench.debuglog import debug_enabled, log_block
from agentic_workbench.errors import PolicyError
from agentic_workbench.models import Decision, Step, ToolCall

if TYPE_CHECKING:
    from agentic_workbench.tools import ToolRegistry

# ---------------------------------------------------------------------------
# LLM_DEBUG: making THINK visible
# ---------------------------------------------------------------------------
# Every policy's `decide()` is the THINK moment of the ReAct loop. With `LLM_DEBUG=1` set, each
# call logs an "AI REQUEST" block (what the brain was shown: the history so far and the tools on
# offer) and an "AI RESPONSE" block (what it decided). The blocks go to stderr via `debuglog.py`
# and never include API keys.


def _history_text(task: str, history: list[Step]) -> str:
    """Render the conversation the policy sees as one readable line per turn."""
    turns = [f"user: {task!r}"]
    for step in history:
        for call in step.tool_calls:
            turns.append(f"assistant: call {call.name}({call.args})")
        for result in step.results:
            label = "tool error" if result.is_error else "tool result"
            turns.append(f"{label} [{result.name}]: {result.output}")
    return " | ".join(turns)


def _decision_text(decision: Decision) -> str:
    """Render a Decision the way a learner reads it: a final answer, or the tool calls."""
    if decision.is_final:
        return f"final answer: {decision.finish!r}"
    return ", ".join(f"call {c.name}({c.args})" for c in decision.tool_calls)


def _log_request(step: int, brain: str, task: str, history: list[Step], tools: str) -> None:
    if not debug_enabled():
        return
    log_block(
        f"AI REQUEST (step {step}, {brain})",
        history=_history_text(task, history),
        tools_offered=tools,
    )


def _log_response(step: int, decision: Decision) -> None:
    if not debug_enabled():
        return
    log_block(f"AI RESPONSE (step {step})", decision=_decision_text(decision))


class Policy(Protocol):
    """The one-method contract every "brain" implements.

    Given the task and everything that has happened so far (`history`), return a `Decision`:
    either "call these tools next" or "here's the final answer". Anything with this method —
    a script, a rule, or a live LLM — can drive the agent.
    """

    def decide(self, task: str, history: list[Step]) -> Decision: ...


class ScriptedPolicy:
    """Returns a pre-programmed sequence of decisions — deterministic agents for tests."""

    def __init__(self, decisions: list[Decision]) -> None:
        self._decisions = decisions

    def decide(self, task: str, history: list[Step]) -> Decision:
        step = len(history) + 1
        _log_request(step, "offline scripted policy", task, history, "(scripted - none offered)")
        idx = len(history)
        if idx < len(self._decisions):
            decision = self._decisions[idx]
        else:
            # Ran off the end of the script — finish to avoid an infinite loop.
            decision = Decision(finish="(scripted policy exhausted)")
        _log_response(step, decision)
        return decision


class HeuristicPolicy:
    """A rules-based offline policy: one tool call, then summarize. No API key required."""

    def decide(self, task: str, history: list[Step]) -> Decision:
        # The debug logging wraps the real decision, so with LLM_DEBUG=1 you can watch this
        # offline brain "think" exactly like the live LLM policies do — no API key needed.
        step = len(history) + 1
        _log_request(
            step,
            "offline heuristic policy",
            task,
            history,
            "calculator, knowledge_search, word_count",
        )
        decision = self._choose(task, history)
        _log_response(step, decision)
        return decision

    def _choose(self, task: str, history: list[Step]) -> Decision:
        if history:  # we already ran a tool; answer from its result
            last = history[-1].results[-1].output if history[-1].results else ""
            return Decision(finish=f"Result: {last}")

        cid = "call-0"
        if re.search(r"\d\s*[-+*/]\s*\d|\bcalcul", task.lower()):
            expr = task
            # Pull out the arithmetic part of the sentence. The match must *start* on a digit
            # or "(" so we don't accidentally grab a run of plain spaces between words.
            match = re.search(r"[\d(][-+*/()\d.\s]*", task)
            if match:
                expr = match.group().strip()
            return Decision(
                tool_calls=[ToolCall(id=cid, name="calculator", args={"expression": expr})]
            )
        if "word" in task.lower() and "count" in task.lower():
            return Decision(tool_calls=[ToolCall(id=cid, name="word_count", args={"text": task})])
        return Decision(
            tool_calls=[ToolCall(id=cid, name="knowledge_search", args={"query": task})]
        )


_SYSTEM = (
    "You are a capable assistant with tools. Think step by step and call a tool when it helps. "
    "When you have enough information, answer the user directly and concisely."
)


class AnthropicPolicy:
    """Real tool-use decisions via Claude; reconstructs the message history each call (stateless)."""  # noqa: E501

    def __init__(self, *, registry: ToolRegistry, model: str, max_tokens: int, api_key: str | None):
        self._registry = registry
        self._model = model
        self._max_tokens = max_tokens
        self._api_key = api_key

    def _messages(self, task: str, history: list[Step]) -> list[dict]:
        # LLM APIs are stateless: they remember nothing between calls. So every step we replay
        # the whole conversation — the task, each tool call the model made, and each result —
        # so the model can see its own past moves before deciding the next one.
        messages: list[dict] = [{"role": "user", "content": task}]
        for step in history:
            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.args}
                        for c in step.tool_calls
                    ],
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.id,
                            "content": r.output,
                            "is_error": r.is_error,
                        }
                        for r in step.results
                    ],
                }
            )
        return messages

    def decide(self, task: str, history: list[Step]) -> Decision:
        import anthropic

        # LLM_DEBUG: log what we're about to show Claude (history + tools), never the API key.
        step = len(history) + 1
        _log_request(
            step,
            f"anthropic/{self._model}",
            task,
            history,
            ", ".join(self._registry.names),
        )
        try:
            response = anthropic.Anthropic(api_key=self._api_key).messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=_SYSTEM,
                tools=cast(Any, self._registry.to_anthropic_tools()),
                messages=cast(Any, self._messages(task, history)),
            )
        except anthropic.APIError as exc:
            raise PolicyError(f"Anthropic request failed: {exc}") from exc

        tool_calls = [
            ToolCall(id=b.id, name=b.name, args=dict(b.input))
            for b in response.content
            if b.type == "tool_use"
        ]
        if tool_calls:
            decision = Decision(tool_calls=tool_calls)
        else:
            text = "".join(b.text for b in response.content if b.type == "text")
            decision = Decision(finish=text or "(no answer)")
        _log_response(step, decision)
        return decision


class GeminiPolicy:
    """Real tool-use decisions via Google Gemini (a free `GEMINI_API_KEY` is enough).

    Same idea as `AnthropicPolicy`, translated to Gemini's dialect:
    - our tools become Gemini **function declarations** (name + description + JSON schema);
    - the model asks for a tool via a **function_call** part, which we map to our `ToolCall`;
    - we send tool results back as **function_response** parts.

    Crucially, the SDK's *automatic* function calling is disabled — the SDK would otherwise run
    tools itself behind the scenes. We want our own agent loop (with its step budget, error
    handling, and transcript) to stay in charge of executing tools.
    """

    def __init__(self, *, registry: ToolRegistry, model: str, api_key: str | None) -> None:
        self._registry = registry
        self._model = model
        self._api_key = api_key

    def _contents(self, task: str, history: list[Step]) -> list[Any]:
        # Like the Anthropic version: replay the whole conversation each call (the API is
        # stateless). Gemini's roles are "user" and "model" instead of "user"/"assistant".
        from google.genai import types

        contents: list[Any] = [types.Content(role="user", parts=[types.Part(text=task)])]
        for step in history:
            # What the model asked for last step (its function calls)...
            contents.append(
                types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(id=c.id, name=c.name, args=c.args)
                        )
                        for c in step.tool_calls
                    ],
                )
            )
            # ...and what our tools returned (function responses), so it can decide what's next.
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=r.name,
                            response={"error" if r.is_error else "result": r.output},
                        )
                        for r in step.results
                    ],
                )
            )
        return contents

    def decide(self, task: str, history: list[Step]) -> Decision:
        from google import genai
        from google.genai import errors as genai_errors
        from google.genai import types

        # LLM_DEBUG: log what we're about to show Gemini (history + tools), never the API key.
        step = len(history) + 1
        _log_request(
            step,
            f"gemini/{self._model}",
            task,
            history,
            ", ".join(self._registry.names),
        )
        config = types.GenerateContentConfig(
            system_instruction=_SYSTEM,
            # Declare our registry's tools so the model knows what it can call.
            tools=[types.Tool(function_declarations=cast(Any, self._registry.to_gemini_tools()))],
            # Keep the SDK from executing tools itself — our loop does that (see module docstring).
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        try:
            response = genai.Client(api_key=self._api_key).models.generate_content(
                model=self._model, contents=self._contents(task, history), config=config
            )
        except genai_errors.APIError as exc:
            raise PolicyError(f"Gemini request failed: {exc}") from exc

        # The reply is a list of "parts": function_call parts mean "run these tools";
        # text parts mean "here's my answer". Map them to our provider-neutral Decision.
        candidate = response.candidates[0] if response.candidates else None
        parts = list(candidate.content.parts or []) if candidate and candidate.content else []
        tool_calls: list[ToolCall] = []
        texts: list[str] = []
        for i, part in enumerate(parts):
            call = getattr(part, "function_call", None)
            text = getattr(part, "text", None)
            if call is not None:
                # Gemini may omit call ids; invent stable ones so results can be matched back.
                cid = call.id or f"call-{i}"
                args = dict(call.args or {})
                tool_calls.append(ToolCall(id=cid, name=call.name or "", args=args))
            elif text:
                texts.append(text)
        if tool_calls:
            decision = Decision(tool_calls=tool_calls)
        else:
            decision = Decision(finish="".join(texts) or "(no answer)")
        _log_response(step, decision)
        return decision
