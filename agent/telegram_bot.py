"""Telegram bot interface for the VPf07 AI-agent (iteration 4).

Wraps the LLM ``Agent`` behind a polling Telegram bot. Supports
``/start``, ``/help``, ``/memory`` and ``/clear`` commands; any other
text is passed to the agent with tool calling.

The bot token and admin chat id come from the environment (``.env``).
The token is never logged or printed.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agent import memory as memory_store
from agent.agent import Agent

logger = logging.getLogger(__name__)

START_TEXT: str = (
    "Привет! Я — VPf07 AI-агент.\n"
    "Задай вопрос или дай задачу — я сам выберу нужные инструменты.\n"
    "Команды: /help, /memory, /clear"
)

HELP_TEXT: str = (
    "Команды:\n"
    "  /start   — приветствие\n"
    "  /help    — эта справка\n"
    "  /memory  — состояние памяти (число сообщений, предпочтения, резюме)\n"
    "  /clear   — очистить память\n"
    "\n"
    "Любой другой текст передаётся агенту. Например:\n"
    "  • Какая сейчас погода в Москве?\n"
    "  • Сколько стоит bitcoin в usd?\n"
    "  • Какой курс EUR к RUB?\n"
    "  • Найди информацию о Python 3.12.\n"
    "  • Создай QR-код для https://topress.tilda.ws/"
)

ACCESS_DENIED_TEXT: str = "Доступ запрещён."


def memory_status_text() -> str:
    """Return a short memory summary (no full history content)."""
    msgs = memory_store.get_recent_messages()
    profile = memory_store.get_profile()
    summary = memory_store.get_summary()

    lines: list[str] = [f"Сообщений в истории: {len(msgs)}"]

    if profile:
        lines.append("Предпочтения: " + ", ".join(sorted(profile.keys())))
    else:
        lines.append("Предпочтений: 0")

    lines.append("Резюме диалога: " + ("есть" if summary else "нет"))
    return "\n".join(lines)


class TelegramBot:
    """Telegram polling bot wrapping an ``Agent`` instance."""

    def __init__(
        self,
        agent: Agent,
        token: str,
        admin_chat_id: str = "",
    ) -> None:
        self.agent: Agent = agent
        self.token: str = token
        self.admin_chat_id: str = admin_chat_id
        self.app: Application = Application.builder().token(token).build()
        self._register_handlers()

    # ------------------------------------------------------------------
    # Access control
    # ------------------------------------------------------------------
    def is_allowed(self, update: Update) -> bool:
        """Return ``True`` if the user may interact with the bot.

        If ``ADMIN_CHAT_ID`` is set, only that chat id is allowed.
        """
        if not self.admin_chat_id:
            return True

        try:
            admin_id = int(self.admin_chat_id)
        except (TypeError, ValueError):
            logger.warning("ADMIN_CHAT_ID некорректен — доступ закрыт")
            return False

        user = update.effective_user
        if user is None:
            return False
        return user.id == admin_id

    # ------------------------------------------------------------------
    # Handler registration
    # ------------------------------------------------------------------
    def _register_handlers(self) -> None:
        self.app.add_handler(CommandHandler("start", self._on_start))
        self.app.add_handler(CommandHandler("help", self._on_help))
        self.app.add_handler(CommandHandler("memory", self._on_memory))
        self.app.add_handler(CommandHandler("clear", self._on_clear))
        self.app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self._on_text)
        )

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    async def _on_start(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        if not self.is_allowed(update):
            await self._reply(update, ACCESS_DENIED_TEXT)
            return
        await self._reply(update, START_TEXT)

    async def _on_help(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        if not self.is_allowed(update):
            await self._reply(update, ACCESS_DENIED_TEXT)
            return
        await self._reply(update, HELP_TEXT)

    async def _on_memory(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        if not self.is_allowed(update):
            await self._reply(update, ACCESS_DENIED_TEXT)
            return
        await self._reply(update, memory_status_text())

    async def _on_clear(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        if not self.is_allowed(update):
            await self._reply(update, ACCESS_DENIED_TEXT)
            return
        memory_store.clear_memory()
        await self._reply(update, "Память очищена.")

    async def _on_text(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        if not self.is_allowed(update):
            await self._reply(update, ACCESS_DENIED_TEXT)
            return

        text = update.message.text if update.message else ""
        if not text or not text.strip():
            return

        # Run the synchronous agent loop without blocking the event loop.
        answer = await asyncio.to_thread(self.agent.run, text.strip())
        await self._reply(update, answer)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    async def _reply(update: Update, text: str) -> None:
        """Reply to the user's message (or send a fallback message)."""
        if update.message is not None:
            await update.message.reply_text(text)
        else:
            await update.effective_chat.send_message(text)

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def run_polling(self) -> None:
        """Start the polling loop (blocking)."""
        self.app.run_polling(allowed_updates=Update.ALL_TYPES)