"""Autonomous tests for agent.telegram_bot — no network, no OpenAI, no bot token.

All handlers are tested with mock Update objects. Agent.run is mocked.
No real Telegram connection is ever made.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch


def _run(coro):
    """Run a coroutine synchronously (Python 3.12 compatible)."""
    return asyncio.run(coro)

import pytest
from telegram import Update

import agent.memory as mem
import agent.telegram_bot as tbot
from agent.telegram_bot import TelegramBot, memory_status_text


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


def _make_update(
    user_id: int = 123,
    text: str = "привет",
) -> MagicMock:
    """Build a mock Update with effective_user and message."""
    update = MagicMock(spec=Update)
    user = SimpleNamespace(id=user_id)
    update.effective_user = user
    update.effective_chat = MagicMock()
    update.effective_chat.send_message = AsyncMock()
    message = MagicMock()
    message.text = text
    message.reply_text = AsyncMock()
    update.message = message
    return update


def _make_bot(
    admin_chat_id: str = "",
    agent_run_return: str = "Ответ агента",
) -> TelegramBot:
    """Build a TelegramBot with a mock agent (no real token connection)."""
    with patch.object(tbot.Application, "builder") as mock_builder:
        mock_builder.return_value.token.return_value.build.return_value = (
            MagicMock()
        )
        agent = MagicMock()
        agent.run = MagicMock(return_value=agent_run_return)
        return TelegramBot(
            agent=agent,
            token="fake-token",
            admin_chat_id=admin_chat_id,
        )


# ---------------------------------------------------------------------------
# memory_status_text
# ---------------------------------------------------------------------------
def test_memory_status_text_no_data():
    """memory_status_text shows zeros when memory is empty."""
    text = memory_status_text()
    assert "0" in text
    assert "Резюме диалога: нет" in text


def test_memory_status_text_with_data():
    """memory_status_text shows counts and preference names."""
    mem.add_message("user", "вопрос")
    mem.add_message("assistant", "ответ")
    mem.set_profile_value("interest", "проект Топресс")

    text = memory_status_text()
    assert "2" in text
    assert "interest" in text
    # Full content not shown.
    assert "ответ" not in text


# ---------------------------------------------------------------------------
# Access control
# ---------------------------------------------------------------------------
def test_access_open_mode():
    """Without ADMIN_CHAT_ID, any user is allowed."""
    bot = _make_bot(admin_chat_id="")
    update = _make_update(user_id=999)
    assert bot.is_allowed(update) is True


def test_access_admin_only_allowed():
    """With ADMIN_CHAT_ID, only the admin user is allowed."""
    bot = _make_bot(admin_chat_id="42")
    update = _make_update(user_id=42)
    assert bot.is_allowed(update) is True


def test_access_admin_only_denied():
    """Non-admin users are rejected when ADMIN_CHAT_ID is set."""
    bot = _make_bot(admin_chat_id="42")
    update = _make_update(user_id=999)
    assert bot.is_allowed(update) is False


def test_access_invalid_admin_id_denies():
    """An invalid ADMIN_CHAT_ID denies everyone."""
    bot = _make_bot(admin_chat_id="not-a-number")
    update = _make_update(user_id=123)
    assert bot.is_allowed(update) is False


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------
def test_start_handler_replies():
    """/start replies with the welcome text."""
    bot = _make_bot()
    update = _make_update(text="/start")
    _run(bot._on_start(update, MagicMock()))
    update.message.reply_text.assert_called_once()
    call_args = update.message.reply_text.call_args.args[0]
    assert "VPf07" in call_args


def test_help_handler_replies():
    """/help replies with command list."""
    bot = _make_bot()
    update = _make_update(text="/help")
    _run(bot._on_help(update, MagicMock()))
    update.message.reply_text.assert_called_once()
    call_args = update.message.reply_text.call_args.args[0]
    assert "/memory" in call_args


def test_memory_handler_replies():
    """/memory replies with the memory summary."""
    bot = _make_bot()
    mem.add_message("user", "тест")
    update = _make_update(text="/memory")
    _run(bot._on_memory(update, MagicMock()))
    update.message.reply_text.assert_called_once()
    call_args = update.message.reply_text.call_args.args[0]
    assert "1" in call_args


def test_clear_handler_clears_memory():
    """/clear wipes memory and confirms."""
    bot = _make_bot()
    mem.add_message("user", "тест")
    update = _make_update(text="/clear")
    _run(bot._on_clear(update, MagicMock()))
    update.message.reply_text.assert_called_once()
    assert mem.get_recent_messages() == []


def test_text_handler_calls_agent():
    """Ordinary text is passed to agent.run and the answer is replied."""
    bot = _make_bot(agent_run_return="Готово!")
    update = _make_update(text="Какая погода в Москве?")
    _run(bot._on_text(update, MagicMock()))

    bot.agent.run.assert_called_once_with("Какая погода в Москве?")
    update.message.reply_text.assert_called_once_with("Готово!")


def test_text_handler_denied_does_not_call_agent():
    """Denied users don't trigger agent.run."""
    bot = _make_bot(admin_chat_id="42")
    update = _make_update(user_id=999, text="вопрос")
    _run(bot._on_text(update, MagicMock()))

    bot.agent.run.assert_not_called()
    call_args = update.message.reply_text.call_args.args[0]
    assert "запрещён" in call_args.lower()


def test_text_handler_empty_message_ignored():
    """Empty text is ignored without calling the agent."""
    bot = _make_bot()
    update = _make_update(text="   ")
    _run(bot._on_text(update, MagicMock()))
    bot.agent.run.assert_not_called()


def test_start_denied_for_non_admin():
    """/start is denied for non-admin when ADMIN_CHAT_ID is set."""
    bot = _make_bot(admin_chat_id="42")
    update = _make_update(user_id=999, text="/start")
    _run(bot._on_start(update, MagicMock()))
    call_args = update.message.reply_text.call_args.args[0]
    assert "запрещён" in call_args.lower()


# ---------------------------------------------------------------------------
# Handler registration
# ---------------------------------------------------------------------------
def test_handlers_registered():
    """The Application has all expected handlers registered."""
    bot = _make_bot()
    bot.app.add_handler.assert_called()
    # 5 handlers: start, help, memory, clear, text
    assert bot.app.add_handler.call_count == 5