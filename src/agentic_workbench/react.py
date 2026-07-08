"""A from-scratch ReAct loop — no framework, so the mechanics are visible.

ReAct = Reason + Act: the policy proposes a tool call (or an answer), the loop executes it, feeds
the observation back, and repeats. The single most important production guard is the **step
budget**: without it, a confused agent loops forever and burns money. The LangGraph version
(`graph.py`) implements the same idea as a state machine; read this first to see what it does.
"""

from __future__ import annotations

from agentic_workbench.debuglog import debug_enabled, log_block
from agentic_workbench.errors import MaxStepsError
from agentic_workbench.models import AgentResult, Step
from agentic_workbench.policy import Policy
from agentic_workbench.tools import ToolRegistry


def run_react(
    *, task: str, registry: ToolRegistry, policy: Policy, max_steps: int = 8
) -> AgentResult:
    """Run the agent until the policy finishes or the step budget is exhausted.

    The whole ReAct pattern lives in this one small loop. Each pass makes three moves:

    1. THINK   — ask the policy (the "brain") what to do next.
    2. ACT     — run whatever tools it asked for.
    3. OBSERVE — record the results in `history`, so the next THINK can see them.

    `max_steps` is the STEP BUDGET: the loop runs at most this many times, so a confused
    agent can never spin forever (and, with a paid API, never burn money forever either).
    """
    history: list[Step] = []
    for step_no in range(1, max_steps + 1):  # <- the step budget: at most `max_steps` laps
        # THINK: the policy looks at the task + everything observed so far and decides.
        decision = policy.decide(task, history)
        if decision.is_final:
            # The policy chose to answer instead of using tools — we're done.
            return AgentResult(
                task=task, answer=decision.finish or "", steps=step_no, transcript=history
            )
        # ACT: execute every requested tool (the model may call several in one step).
        results = [registry.execute(call) for call in decision.tool_calls]
        # OBSERVE: append what happened to the history; the next loop iteration feeds it
        # back to the policy, which is how the agent "sees" its tools' output.
        # (With LLM_DEBUG=1 each result is also printed, completing the THINK -> ACT -> OBSERVE
        # trace: the policy logs THINK, this logs what the ACT produced and OBSERVE feeds back.)
        if debug_enabled():
            for result in results:
                log_block(f"TOOL RESULT (step {step_no})", tool=result.name, output=result.output)
        history.append(Step(tool_calls=decision.tool_calls, results=results))

    # Budget exhausted without a final answer — fail loudly rather than loop forever.
    raise MaxStepsError(f"Agent did not finish within {max_steps} steps.")
