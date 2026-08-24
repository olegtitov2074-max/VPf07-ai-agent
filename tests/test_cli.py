"""Autonomous tests for run.py CLI commands.

No network, no OpenAI, no subprocess — commands are tested directly
against the memory layer with an isolated memory.json.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import agent.memory as mem
import run as cli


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


def test_help_command():
    """/help lists all commands and does not exit."""
    response, should_exit = cli.handle_command("/help", None)
    assert should_exit is False
    assert "/exit" in response
    assert "/memory" in response
    assert "/clear" in response
    assert "/help" in response


def test_exit_command():
    """/exit signals termination."""
    response, should_exit = cli.handle_command("/exit", None)
    assert should_exit is True
    assert "до свидания" in response.lower()


def test_memory_command_shows_summary():
    """/memory shows message count and preference names only."""
    mem.add_message("user", "тест")
    mem.add_message("assistant", "ответ")
    mem.set_profile_value("interest", "проект Топресс")

    response, should_exit = cli.handle_command("/memory", None)

    assert should_exit is False
    assert "2" in response  # two messages
    assert "interest" in response
    # The full history content is NOT shown.
    assert "ответ" not in response
    assert "Резюме диалога: нет" in response


def test_clear_command_clears_memory():
    """/clear wipes recent_messages, summary and profile."""
    mem.add_message("user", "тест")
    mem.set_summary("резюме")
    mem.set_profile_value("interest", "Топресс")

    response, should_exit = cli.handle_command("/clear", None)

    assert should_exit is False
    assert "очищена" in response.lower()
    assert mem.get_recent_messages() == []
    assert mem.get_summary() == ""
    assert mem.get_profile() == {}


def test_non_command_returns_none():
    """Ordinary text is not a command: (None, False) is returned."""
    agent_mock = MagicMock()
    response, should_exit = cli.handle_command("привет, что ты умеешь?", agent_mock)

    assert response is None
    assert should_exit is False
    agent_mock.run.assert_not_called()


def test_unknown_slash_command_passed_to_agent():
    """Text starting with / but not a known command goes to the agent."""
    response, should_exit = cli.handle_command("/unknown", MagicMock())
    assert response is None
    assert should_exit is False