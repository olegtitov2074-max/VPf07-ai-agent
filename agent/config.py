"""Safe configuration helpers for the VPf07 AI-agent.

All paths are derived from the project root (parent of the ``agent`` package).
Configuration values are read from environment variables. If ``.env`` exists,
it is loaded via ``python-dotenv`` — but ``.env`` is never created
automatically, and no secret values are logged or printed.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env if it exists (never create it)
# ---------------------------------------------------------------------------
_ENV_PATH: Path = Path(__file__).resolve().parent.parent / ".env"
if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_DEFAULT_BASE_URL: str = "https://api.proxyapi.ru/openai/v1"
_DEFAULT_MODEL: str = "gpt-3.5-turbo"
_DEFAULT_TEMPERATURE: float = 0.2
_DEFAULT_MEMORY_LIMIT: int = 50


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------
def get_project_root() -> Path:
    """Return the project root (parent of the ``agent`` package)."""
    return Path(__file__).resolve().parent.parent


def get_workspace_dir() -> Path:
    """Return the ``workspace`` directory, creating it if necessary."""
    ws = get_project_root() / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def get_memory_path() -> Path:
    """Return the path to ``memory.json`` in the project root."""
    return get_project_root() / "memory.json"


def get_memory_limit() -> int:
    """Return the maximum number of stored messages.

    Reads ``AGENT_MEMORY_LIMIT`` from the environment. Returns 50 if the
    value is missing, invalid, or less than 2.
    """
    raw = os.environ.get("AGENT_MEMORY_LIMIT", str(_DEFAULT_MEMORY_LIMIT))
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MEMORY_LIMIT
    if n < 2:
        return _DEFAULT_MEMORY_LIMIT
    return n


def get_openai_base_url() -> str:
    """Return the OpenAI-compatible base URL (without trailing slash).

    Default is the ProxyAPI endpoint. The SDK appends ``/chat/completions``
    automatically, so it must not be included here.
    """
    url = os.environ.get("OPENAI_BASE_URL", _DEFAULT_BASE_URL)
    return url.rstrip("/")


def get_openai_model() -> str:
    """Return the model name (default ``gpt-3.5-turbo``)."""
    return os.environ.get("OPENAI_MODEL", _DEFAULT_MODEL)


def get_openai_api_key() -> str:
    """Return the OpenAI API key from the environment (or ``.env``).

    The value is never logged or printed. Returns an empty string if the
    variable is not set.
    """
    return os.environ.get("OPENAI_API_KEY", "")


def get_temperature() -> float:
    """Return the sampling temperature (default 0.2).

    Returns 0.2 if the value is missing or invalid.
    """
    raw = os.environ.get("TEMPERATURE", str(_DEFAULT_TEMPERATURE))
    try:
        return float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_TEMPERATURE


def get_bot_token() -> str:
    """Return the Telegram bot token from the environment (``.env``).

    The value is never logged or printed. Returns an empty string if the
    variable is not set.
    """
    return os.environ.get("BOT_TOKEN", "")


def get_admin_chat_id() -> str:
    """Return the allowed Telegram admin chat id.

    Empty string means the bot is open to any user.
    """
    return os.environ.get("ADMIN_CHAT_ID", "")
