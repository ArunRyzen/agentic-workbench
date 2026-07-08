"""LLM_DEBUG: a tiny stderr logger that makes the agent loop visible.

Set the environment variable `LLM_DEBUG=1` — or put `LLM_DEBUG=1` in the project's `.env` file —
and every THINK / ACT / OBSERVE moment is printed to **stderr** as a plain-ASCII block (stderr so
it never mixes with the agent's real stdout answer). Unset it (or set "0"/"false") and this
module does nothing at all. There are only two functions:

- `debug_enabled()` — is the switch on?
- `log_block(title, **fields)` — print one framed block, one `key: value` line per field.

Never pass secrets (API keys) as fields; callers only log tasks, history, tools, and decisions.
Long fields are truncated so a huge history can't flood the terminal.
"""

from __future__ import annotations

import functools
import os
import sys

# Anything longer than this per field is cut off — debug output should be skimmable.
_MAX_FIELD_CHARS = 2000


def _is_truthy(value: str) -> bool:
    """The one truthiness rule: anything except "" / "0" / "false" (case-insensitive) is on."""
    return value.strip().lower() not in ("", "0", "false")


@functools.lru_cache(maxsize=1)
def debug_enabled() -> bool:
    """True when `LLM_DEBUG` is truthy — from the real environment first, then `.env`.

    Precedence (first source that exists wins):

    1. The **real environment variable** `LLM_DEBUG`. If it is set at all — even to "0" —
       it is the answer, and the `.env` file is never consulted. That way a quick
       `LLM_DEBUG=0` on the command line always silences debug output, no matter what
       the `.env` file says.
    2. Otherwise, the `LLM_DEBUG` entry in the **`.env` file** in the current working
       directory (the same file where the API keys live), so you can flip debugging on
       for a project without exporting anything in your shell.
    3. Neither set → disabled.

    The result is cached with `lru_cache` because this is called for every debug block;
    tests reset it between runs with `debug_enabled.cache_clear()`.
    """
    # 1) The real environment variable wins whenever it is set.
    env_value = os.environ.get("LLM_DEBUG")
    if env_value is not None:
        return _is_truthy(env_value)

    # 2) Fall back to the project's `.env` file. `python-dotenv` ships as a dependency of
    #    pydantic-settings, but if it's ever missing we just treat debug as off rather
    #    than crash — debug logging must never break the actual agent.
    try:
        from dotenv import dotenv_values
    except ImportError:
        return False
    file_value = dotenv_values(".env", encoding="utf-8-sig").get("LLM_DEBUG")
    return _is_truthy(file_value) if file_value is not None else False


def log_block(title: str, **fields: object) -> None:
    """Print one debug block to stderr; a silent no-op unless `LLM_DEBUG` is truthy.

    Example::

        === AI RESPONSE (step 2) ===
        decision: call calculator({'expression': '12 * (3 + 4)'})
        ============================
    """
    if not debug_enabled():
        return
    header = f"=== {title} ==="
    lines = [header]
    for key, value in fields.items():
        line = f"{key.replace('_', ' ')}: {value}"
        if len(line) > _MAX_FIELD_CHARS:
            line = line[:_MAX_FIELD_CHARS] + "... [truncated]"
        lines.append(line)
    lines.append("=" * len(header))
    print("\n".join(lines), file=sys.stderr)
