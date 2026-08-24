"""Long-term agent memory stored in a local ``memory.json`` file.

The file has three sections::

    {
      "profile": {},
      "conversation_summary": "",
      "recent_messages": []
    }

Security rules:
- Only ``user`` and ``assistant`` roles are stored (never ``system``).
- Secret-like values are redacted by :func:`sanitize_memory_text`.
- Profile keys such as *password*, *token*, *secret*, *api_key*, *key*
  are rejected.
- A single message is truncated to 4 000 characters.
- Tracebacks and technical errors are never stored.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from agent.config import get_memory_limit, get_memory_path

# ---------------------------------------------------------------------------
# Module-level overrides (for testing with tmp_path)
# ---------------------------------------------------------------------------
_memory_path: Path | None = None
_memory_limit: int | None = None

_MAX_MESSAGE_LENGTH: int = 4_000

_EMPTY_MEMORY: dict = {
    "profile": {},
    "conversation_summary": "",
    "recent_messages": [],
}

_FORBIDDEN_PROFILE_KEYS: frozenset[str] = frozenset(
    {"password", "token", "secret", "api_key", "key"}
)

# Secret patterns for sanitisation
_SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"\b\d{8,}:[A-Za-z0-9_-]{30,}\b"),
    re.compile(r"OPENAI_API_KEY\s*=\s*\S+", re.IGNORECASE),
    re.compile(r"BOT_TOKEN\s*=\s*\S+", re.IGNORECASE),
    re.compile(r"Authorization\s*:\s*Bearer\s+\S+", re.IGNORECASE),
    re.compile(r"password\s*[=:]\s*\S+", re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _get_path() -> Path:
    """Return the active memory file path (overridable in tests)."""
    return _memory_path if _memory_path is not None else get_memory_path()


def _get_limit() -> int:
    """Return the active message limit (overridable in tests)."""
    return _memory_limit if _memory_limit is not None else get_memory_limit()


def _empty_memory() -> dict:
    """Return a fresh copy of the empty memory structure."""
    return json.loads(json.dumps(_EMPTY_MEMORY))


def _looks_like_secret(text: str) -> bool:
    """Return ``True`` if *text* matches any secret pattern."""
    return any(pat.search(text) for pat in _SECRET_PATTERNS)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def sanitize_memory_text(text: str) -> str:
    """Redact secret-like substrings from *text*.

    Replaces OpenAI keys, Telegram tokens, ``OPENAI_API_KEY=...``,
    ``BOT_TOKEN=...``, ``Authorization: Bearer ...`` and
    ``password=...`` / ``password: ...`` with ``[REDACTED]``.

    The result is truncated to 4 000 characters.
    """
    if not text:
        return ""
    result = text
    for pat in _SECRET_PATTERNS:
        result = pat.sub("[REDACTED]", result)
    if len(result) > _MAX_MESSAGE_LENGTH:
        result = result[:_MAX_MESSAGE_LENGTH]
    return result


def load_memory() -> dict:
    """Load memory from ``memory.json``.

    If the file does not exist, creates it with an empty structure.
    If the file contains invalid JSON, a ``.broken`` backup is created
    and a fresh empty structure is returned (the original file is not
    deleted silently).
    """
    path = _get_path()

    if not path.exists():
        mem = _empty_memory()
        save_memory(mem)
        return mem

    try:
        raw = path.read_text(encoding="utf-8")
        mem = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        # Create a backup with .broken extension
        backup = path.with_suffix(path.suffix + ".broken")
        try:
            backup.write_bytes(path.read_bytes())
        except OSError:
            pass  # Best-effort backup
        mem = _empty_memory()
        save_memory(mem)
        return mem

    # Validate / normalise structure
    if not isinstance(mem, dict):
        mem = _empty_memory()
    mem.setdefault("profile", {})
    mem.setdefault("conversation_summary", "")
    mem.setdefault("recent_messages", [])
    if not isinstance(mem["profile"], dict):
        mem["profile"] = {}
    if not isinstance(mem["conversation_summary"], str):
        mem["conversation_summary"] = ""
    if not isinstance(mem["recent_messages"], list):
        mem["recent_messages"] = []
    return mem


def save_memory(memory: dict) -> None:
    """Write *memory* to ``memory.json`` (UTF-8, indented)."""
    path = _get_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(memory, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def add_message(role: str, content: str) -> None:
    """Append a message to ``recent_messages``.

    Only ``user`` and ``assistant`` roles are accepted. The content is
    sanitised and truncated. When the list exceeds the limit, only the
    last *N* messages are kept.
    """
    if role not in ("user", "assistant"):
        return
    if not content or not content.strip():
        return

    # Never store tracebacks
    if "Traceback (most recent call last)" in content:
        content = "[техническая ошибка — детали опущены]"

    content = sanitize_memory_text(content)
    if not content.strip():
        return

    mem = load_memory()
    mem["recent_messages"].append({"role": role, "content": content})

    limit = _get_limit()
    if len(mem["recent_messages"]) > limit:
        mem["recent_messages"] = mem["recent_messages"][-limit:]

    save_memory(mem)


def get_recent_messages() -> list[dict[str, str]]:
    """Return the list of recent messages (newest last)."""
    return load_memory()["recent_messages"]


def get_summary() -> str:
    """Return the conversation summary string."""
    return load_memory().get("conversation_summary", "")


def set_summary(summary: str) -> None:
    """Set the conversation summary (sanitised)."""
    mem = load_memory()
    mem["conversation_summary"] = sanitize_memory_text(summary)
    save_memory(mem)


def set_profile_value(key: str, value: str) -> bool:
    """Store a neutral preference in the profile.

    Returns ``True`` on success, ``False`` if the key or value is
    unsafe (forbidden key name or secret-like value).
    """
    if not key or not key.strip():
        return False
    if not value or not value.strip():
        return False

    if key.strip().lower() in _FORBIDDEN_PROFILE_KEYS:
        return False

    if _looks_like_secret(value):
        return False

    # Also check the key for secret-like patterns
    if _looks_like_secret(key):
        return False

    mem = load_memory()
    mem["profile"][key.strip()] = sanitize_memory_text(value.strip())
    save_memory(mem)
    return True


def get_profile() -> dict[str, str]:
    """Return the profile dictionary."""
    return load_memory().get("profile", {})


def clear_memory() -> None:
    """Reset memory to the empty structure."""
    save_memory(_empty_memory())
