"""Configuration from the environment / `.env`.

Each field below maps to an environment variable of the same name in UPPER_CASE
(pydantic-settings does the reading): `gemini_api_key` <- `GEMINI_API_KEY`, and so on.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Which "brain" drives the agent. "auto" picks the best available: Gemini if GEMINI_API_KEY
    # is set, else Anthropic if ANTHROPIC_API_KEY is set, else the offline heuristic.
    # Set "gemini" / "anthropic" / "heuristic" to force one.
    policy: str = Field(default="auto")

    # Google Gemini (a free key from https://aistudio.google.com/apikey works).
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash")

    # Anthropic Claude (optional alternative).
    anthropic_api_key: str | None = Field(default=None)
    anthropic_model: str = Field(default="claude-opus-4-8")
    max_tokens: int = Field(default=1024)

    # Safety: the STEP BUDGET. This caps how many think->act rounds the agent may take before
    # it is forced to stop — the guard against runaway loops (see react.py and graph.py).
    max_steps: int = Field(default=8)


def load_settings() -> Settings:
    return Settings()
