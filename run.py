"""Interactive CLI for the VPf07 AI-agent (iteration 3).

Starts an interactive loop. Checks ``OPENAI_API_KEY`` (without printing it),
supports ``/help``, ``/memory``, ``/clear`` and ``/exit`` commands, and
passes any other text to the LLM agent with tool calling.

No ``.env`` is created or modified. No tools are called at startup.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

from agent import memory as memory_store
from agent.agent import Agent
from agent.config import get_openai_api_key

HELP_TEXT: str = (
    "Команды:\n"
    "  /help    — показать эту справку\n"
    "  /memory  — состояние памяти (число сообщений, предпочтения, резюме)\n"
    "  /clear   — очистить память\n"
    "  /exit    — завершить работу\n"
    "\n"
    "Любой другой текст передаётся агенту."
)

HELLO_TEXT: str = (
    "VPf07 AI-агент запущен. Введите запрос или команду (/help для справки)."
)


def setup_logging() -> None:
    """Configure logging from ``LOG_LEVEL`` (default INFO)."""
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
    )


def memory_status_text() -> str:
    """Return a short memory summary (no full history content)."""
    msgs = memory_store.get_recent_messages()
    profile = memory_store.get_profile()
    summary = memory_store.get_summary()

    lines: list[str] = [f"Сообщений в истории: {len(msgs)}"]

    if profile:
        lines.append(
            "Предпочтения: " + ", ".join(sorted(profile.keys()))
        )
    else:
        lines.append("Предпочтений: 0")

    lines.append("Резюме диалога: " + ("есть" if summary else "нет"))
    return "\n".join(lines)


def handle_command(
    text: str,
    agent: Optional[Agent],
) -> tuple[Optional[str], bool]:
    """Handle a CLI command.

    Returns ``(response, should_exit)``. For non-command text returns
    ``(None, False)`` so the caller can pass it to the agent.
    """
    cmd = text.strip().lower()

    if cmd == "/exit":
        return "Завершение работы. До свидания!", True

    if cmd == "/help":
        return HELP_TEXT, False

    if cmd == "/memory":
        return memory_status_text(), False

    if cmd == "/clear":
        memory_store.clear_memory()
        return "Память очищена.", False

    return (None, False)


def main() -> int:
    setup_logging()

    api_key = get_openai_api_key()
    if not api_key:
        print(
            "OPENAI_API_KEY не задан. Добавьте ключ в файл .env "
            "(см. .env.example)."
        )
        return 1

    agent = Agent(api_key=api_key)
    print(HELLO_TEXT)

    while True:
        try:
            text = input("Вы: ")
        except (KeyboardInterrupt, EOFError):
            print("\nДо свидания!")
            break

        if not text.strip():
            continue

        response, should_exit = handle_command(text, agent)
        if response is not None:
            print(response)
            if should_exit:
                break
            continue

        # Non-command text → agent
        answer = agent.run(text)
        print(f"Агент: {answer}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
