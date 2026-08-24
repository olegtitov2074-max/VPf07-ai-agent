"""Autonomous tests for agent.memory — no network, no .env, no OpenAI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.memory as mem


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _isolated_memory(tmp_path: Path):
    """Redirect memory.json to a temporary directory for every test."""
    old_path = mem._memory_path
    old_limit = mem._memory_limit
    mem._memory_path = tmp_path / "memory.json"
    mem._memory_limit = None
    yield
    mem._memory_path = old_path
    mem._memory_limit = old_limit


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_missing_file_created_with_structure():
    """A missing memory.json is created with the correct empty structure."""
    path: Path = mem._memory_path  # type: ignore[assignment]
    assert not path.exists()

    data = mem.load_memory()

    assert path.exists()
    assert data["profile"] == {}
    assert data["conversation_summary"] == ""
    assert data["recent_messages"] == []


def test_add_message_preserves_order():
    """user and assistant messages are stored in the correct order."""
    mem.add_message("user", "Привет")
    mem.add_message("assistant", "Здравствуйте!")

    msgs = mem.get_recent_messages()
    assert len(msgs) == 2
    assert msgs[0] == {"role": "user", "content": "Привет"}
    assert msgs[1] == {"role": "assistant", "content": "Здравствуйте!"}


def test_message_limit_keeps_last_n():
    """When the limit is exceeded, only the last N messages are kept."""
    mem._memory_limit = 3
    for i in range(5):
        mem.add_message("user", f"сообщение {i}")

    msgs = mem.get_recent_messages()
    assert len(msgs) == 3
    assert msgs[0]["content"] == "сообщение 2"
    assert msgs[-1]["content"] == "сообщение 4"


def test_openai_key_redacted():
    """A string with sk-... is not stored in plain text."""
    secret = "Мой ключ sk-abcdefghijklmnopqrstuvwxyz1234567890abc"
    mem.add_message("user", secret)

    msgs = mem.get_recent_messages()
    assert len(msgs) == 1
    assert "sk-abc" not in msgs[0]["content"]
    assert "[REDACTED]" in msgs[0]["content"]


def test_bot_token_redacted():
    """A string with BOT_TOKEN=... is not stored in plain text."""
    secret = "BOT_TOKEN=123456789:AAExampleTokenForTestingPurposesOnlyXYZ"
    mem.add_message("user", secret)

    msgs = mem.get_recent_messages()
    assert len(msgs) == 1
    assert "BOT_TOKEN=" not in msgs[0]["content"]
    assert "[REDACTED]" in msgs[0]["content"]


def test_unsafe_profile_rejected():
    """Unsafe profile keys and secret-like values are rejected."""
    assert mem.set_profile_value("password", "hello") is False
    assert mem.set_profile_value("token", "abc") is False
    assert mem.set_profile_value("api_key", "xyz") is False
    assert mem.set_profile_value("interest", "sk-abcdefghijklmnopqrstuvwxyz1234567890abc") is False

    profile = mem.get_profile()
    assert profile == {}


def test_clear_memory_resets_everything():
    """clear_memory empties recent_messages, summary and profile."""
    mem.add_message("user", "тест")
    mem.set_summary("какое-то резюме")
    mem.set_profile_value("interest", "проект Топресс")

    mem.clear_memory()

    data = mem.load_memory()
    assert data["recent_messages"] == []
    assert data["conversation_summary"] == ""
    assert data["profile"] == {}


def test_broken_json_creates_backup():
    """Corrupted JSON creates a .broken backup and fresh empty memory."""
    path: Path = mem._memory_path  # type: ignore[assignment]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{invalid json!!!", encoding="utf-8")

    data = mem.load_memory()

    assert data["profile"] == {}
    assert data["recent_messages"] == []

    backup = path.with_suffix(path.suffix + ".broken")
    assert backup.exists()
