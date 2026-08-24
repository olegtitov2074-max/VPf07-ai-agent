"""Entry point for the Telegram bot of the VPf07 AI-agent.

Run with ``python run_bot.py``. Requires ``OPENAI_API_KEY`` and
``BOT_TOKEN`` in ``.env``. Secret values are never printed.
"""

from __future__ import annotations

import logging
import os
import sys

from agent.agent import Agent
from agent.config import get_admin_chat_id, get_bot_token, get_openai_api_key
from agent.telegram_bot import TelegramBot


def setup_logging() -> None:
    """Configure logging from ``LOG_LEVEL`` (default INFO)."""
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
    )


def main() -> int:
    setup_logging()

    api_key = get_openai_api_key()
    if not api_key:
        print(
            "OPENAI_API_KEY не задан. Добавьте ключ в файл .env "
            "(см. .env.example)."
        )
        return 1

    token = get_bot_token()
    if not token:
        print(
            "BOT_TOKEN не задан. Добавьте токен бота в файл .env "
            "(см. .env.example)."
        )
        return 1

    agent = Agent(api_key=api_key)
    bot = TelegramBot(
        agent=agent,
        token=token,
        admin_chat_id=get_admin_chat_id(),
    )

    print("Telegram-бот запущен (polling). Завершение — Ctrl+C.")
    bot.run_polling()
    return 0


if __name__ == "__main__":
    sys.exit(main())