"""LLM_DEBUG: silent when unset, a full THINK/ACT/OBSERVE stderr trace when set — all offline."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_workbench.debuglog import debug_enabled, log_block
from agentic_workbench.graph import LangGraphAgent
from agentic_workbench.policy import HeuristicPolicy, ScriptedPolicy
from agentic_workbench.react import run_react
from agentic_workbench.tools import default_registry
from tests.conftest import calc, finish


def _run_offline() -> None:
    """A full offline agent run: heuristic policy -> calculator -> answer. No keys, no network."""
    run_react(task="what is 12 * (3 + 4)?", registry=default_registry(), policy=HeuristicPolicy())


# ---------------------------------------------------------------------------
# The switch itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1", True), ("true", True), ("yes", True), ("0", False), ("false", False), ("FALSE", False)],
)
def test_debug_enabled_reads_the_env_var(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv("LLM_DEBUG", value)
    debug_enabled.cache_clear()
    assert debug_enabled() is expected


def test_debug_disabled_when_unset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # chdir to an empty tmp dir so a developer's real `.env` can't turn debug on here.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_DEBUG", raising=False)
    debug_enabled.cache_clear()
    assert debug_enabled() is False


# ---------------------------------------------------------------------------
# The `.env` fallback (env var wins; `.env` is only read when the var is unset)
# ---------------------------------------------------------------------------


def test_env_file_enables_debug(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("LLM_DEBUG=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_DEBUG", raising=False)  # no env var -> fall back to .env
    debug_enabled.cache_clear()
    assert debug_enabled() is True


def test_env_var_beats_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("LLM_DEBUG=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_DEBUG", "0")  # the real env var wins, even when it says "off"
    debug_enabled.cache_clear()
    assert debug_enabled() is False


def test_disabled_when_neither_env_var_nor_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)  # empty dir: no .env here
    monkeypatch.delenv("LLM_DEBUG", raising=False)
    debug_enabled.cache_clear()
    assert debug_enabled() is False


# ---------------------------------------------------------------------------
# Silence when off
# ---------------------------------------------------------------------------


def test_agent_run_is_silent_when_unset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # chdir to an empty tmp dir so a developer's real `.env` can't turn debug on here.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_DEBUG", raising=False)
    debug_enabled.cache_clear()
    _run_offline()
    assert capsys.readouterr().err == ""


def test_agent_run_is_silent_when_set_to_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_DEBUG", "0")
    debug_enabled.cache_clear()
    _run_offline()
    assert capsys.readouterr().err == ""


# ---------------------------------------------------------------------------
# The trace when on (offline heuristic policy — proves it needs no API key)
# ---------------------------------------------------------------------------


def test_heuristic_run_traces_think_act_observe(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_DEBUG", "1")
    debug_enabled.cache_clear()
    _run_offline()
    err = capsys.readouterr().err

    # THINK (step 1): what the brain saw and which tools were on offer.
    assert "=== AI REQUEST (step 1, offline heuristic policy) ===" in err
    assert "history: user: 'what is 12 * (3 + 4)?'" in err
    assert "tools offered: calculator, knowledge_search, word_count" in err
    # ...and what it decided.
    assert "=== AI RESPONSE (step 1) ===" in err
    assert "decision: call calculator({'expression': '12 * (3 + 4)'})" in err
    # ACT/OBSERVE (step 1): the tool's output as it's fed back.
    assert "=== TOOL RESULT (step 1) ===" in err
    assert "output: 84.0" in err
    # THINK (step 2): the brain now sees the observation and finishes.
    assert "=== AI REQUEST (step 2, offline heuristic policy) ===" in err
    assert "tool result [calculator]: 84.0" in err
    assert "decision: final answer: 'Result: 84.0'" in err


def test_scripted_policy_traces_too(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_DEBUG", "1")
    debug_enabled.cache_clear()
    run_react(
        task="add 2 and 2",
        registry=default_registry(),
        policy=ScriptedPolicy([calc("2+2"), finish("The answer is 4.")]),
    )
    err = capsys.readouterr().err
    assert "=== AI REQUEST (step 1, offline scripted policy) ===" in err
    assert "=== TOOL RESULT (step 1) ===" in err
    assert "decision: final answer: 'The answer is 4.'" in err


def test_langgraph_engine_traces_tool_results(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_DEBUG", "1")
    debug_enabled.cache_clear()
    agent = LangGraphAgent(
        registry=default_registry(), policy=ScriptedPolicy([calc("10 / 2"), finish("It is 5.")])
    )
    agent.run("compute 10/2", thread_id="t-debug")
    err = capsys.readouterr().err
    assert "=== AI REQUEST (step 1, offline scripted policy) ===" in err
    assert "=== TOOL RESULT (step 1) ===" in err
    assert "output: 5.0" in err


# ---------------------------------------------------------------------------
# Truncation — huge fields must not flood the terminal
# ---------------------------------------------------------------------------


def test_long_fields_are_truncated(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_DEBUG", "1")
    debug_enabled.cache_clear()
    log_block("AI REQUEST (step 1, test)", history="x" * 5000)
    err = capsys.readouterr().err
    assert "... [truncated]" in err
    assert "x" * 5000 not in err
