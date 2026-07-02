"""Composition root: build a policy and agent from settings.

This is the only place that decides *which* brain drives the agent. Preference order:
Gemini (free API key) -> Anthropic -> the offline heuristic. Falling back to the heuristic when
no key is configured means the agent always runs end to end with zero setup.
"""

from __future__ import annotations

from agentic_workbench.config import Settings
from agentic_workbench.graph import LangGraphAgent
from agentic_workbench.policy import AnthropicPolicy, GeminiPolicy, HeuristicPolicy, Policy
from agentic_workbench.tools import ToolRegistry, default_registry


def build_policy(settings: Settings, registry: ToolRegistry) -> Policy:
    # Prefer Gemini whenever a GEMINI_API_KEY is set (POLICY=auto or POLICY=gemini).
    if settings.policy in ("auto", "gemini") and settings.gemini_api_key:
        return GeminiPolicy(
            registry=registry,
            model=settings.gemini_model,
            api_key=settings.gemini_api_key,
        )
    if settings.policy in ("auto", "anthropic") and settings.anthropic_api_key:
        return AnthropicPolicy(
            registry=registry,
            model=settings.anthropic_model,
            max_tokens=settings.max_tokens,
            api_key=settings.anthropic_api_key,
        )
    # No key (or POLICY=heuristic): stay offline with the rules-based policy.
    return HeuristicPolicy()


def build_agent(settings: Settings) -> LangGraphAgent:
    registry = default_registry()
    policy = build_policy(settings, registry)
    return LangGraphAgent(registry=registry, policy=policy, max_steps=settings.max_steps)
