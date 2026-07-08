"""LLM_DEBUG: a tiny stderr logger that makes the agent loop visible.

Set the environment variable `LLM_DEBUG=1` and every THINK / ACT / OBSERVE moment is printed to
**stderr** as a plain-ASCII block (stderr so it never mixes with the agent's real stdout answer).
Unset it (or set "0"/"false") and this module does nothing at all. There are only two functions:

- `debug_enabled()` — is the switch on?
- `log_block(title, **fields)` — print one framed block, one `key: value` line per field.

Never pass secrets (API keys) as fields; callers only log tasks, history, tools, and decisions.
Long fields are truncated so a huge history can't flood the terminal.
"""

from __future__ import annotations

import os
import sys

# Anything longer than this per field is cut off — debug output should be skimmable.
_MAX_FIELD_CHARS = 2000


def debug_enabled() -> bool:
    """True when `LLM_DEBUG` is set to anything except "" / "0" / "false" (case-insensitive)."""
    return os.environ.get("LLM_DEBUG", "").strip().lower() not in ("", "0", "false")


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
