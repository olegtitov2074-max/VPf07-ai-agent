"""LLM agent with tool calling for the VPf07 AI-agent (iteration 3).

The agent uses ProxyAPI (OpenAI-compatible) through ``langchain-openai``
and selects tools automatically via ``langchain.agents.create_agent``.

Memory: only sanitised user messages and final answers are stored.
Logging: tool names only — never full prompts, answers or memory content.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI

from agent import memory as memory_store
from agent import tools as agent_tools
from agent.config import (
    get_openai_api_key,
    get_openai_base_url,
    get_openai_model,
    get_temperature,
)
from agent.prompts import FULL_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# Number of recent messages from memory to include as context.
_HISTORY_CONTEXT_LIMIT: int = 10

# ---------------------------------------------------------------------------
# Tool registration (Russian descriptions)
# ---------------------------------------------------------------------------
_TOOL_SPECS: list[tuple[Any, str, str]] = [
    (
        agent_tools.web_search,
        "web_search",
        "Поиск актуальной информации в интернете через DuckDuckGo. "
        "Используй для свежих новостей, фактов, документации и событий.",
    ),
    (
        agent_tools.get_weather,
        "get_weather",
        "Получение текущей погоды в городе через Open-Meteo. "
        "Возвращает температуру, скорость ветра и описание.",
    ),
    (
        agent_tools.get_crypto_price,
        "get_crypto_price",
        "Получение текущей цены криптовалюты (bitcoin, ethereum, litecoin) "
        "в валюте usd/eur/rub через CoinGecko.",
    ),
    (
        agent_tools.get_exchange_rate,
        "get_exchange_rate",
        "Получение курса обычных валют (например, EUR к RUB, USD к RUB) "
        "через Frankfurter API.",
    ),
    (
        agent_tools.file_read,
        "file_read",
        "Безопасное чтение файла из папки workspace. "
        "Поддерживает .txt, .md, .json, .csv.",
    ),
    (
        agent_tools.file_write,
        "file_write",
        "Безопасная запись файла в папку workspace. "
        "Поддерживает .txt, .md, .json, .csv. Существующие файлы не "
        "перезаписываются без overwrite=True.",
    ),
    (
        agent_tools.generate_qr_code,
        "generate_qr_code",
        "Генерация QR-кода в PNG-файл внутри workspace из текста или URL.",
    ),
    (
        agent_tools.run_safe_command,
        "run_safe_command",
        "Выполнение только разрешённых диагностических команд: "
        "python --version, python -m pip --version, dir, where python.",
    ),
    (
        agent_tools.save_user_preference,
        "save_user_preference",
        "Сохранение нейтрального предпочтения пользователя в память "
        "(например, интерес к проекту или теме).",
    ),
]


def _make_tools() -> list[StructuredTool]:
    """Build the list of LangChain tools with Russian descriptions."""
    return [
        StructuredTool.from_function(
            func=func,
            name=name,
            description=description,
        )
        for func, name, description in _TOOL_SPECS
    ]


# ---------------------------------------------------------------------------
# Callback logger (logs tool names only, never content)
# ---------------------------------------------------------------------------
class ToolCallLogger(BaseCallbackHandler):
    """Logs tool invocation events without logging their content."""

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> Any:
        logger.info("Инструмент: %s", serialized.get("name"))
        return None

    def on_tool_end(self, output: Any, **kwargs: Any) -> Any:
        logger.info("Инструмент выполнен успешно")
        return None

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> Any:
        logger.warning("Инструмент завершился ошибкой")
        return None


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_agent(api_key: str | None = None) -> Any:
    """Build a compiled LangChain agent with tool calling.

    Model and temperature are taken from the environment configuration
    (``.env``). The API key is passed explicitly and never logged.
    """
    key = api_key or get_openai_api_key()
    model = ChatOpenAI(
        api_key=key,
        base_url=get_openai_base_url(),
        model=get_openai_model(),
        temperature=get_temperature(),
    )
    return create_agent(
        model=model,
        tools=_make_tools(),
        system_prompt=FULL_SYSTEM_PROMPT,
    )


# ---------------------------------------------------------------------------
# Agent wrapper
# ---------------------------------------------------------------------------
class Agent:
    """Interactive agent wrapper: memory context + tool calling loop."""

    def __init__(
        self,
        api_key: str | None = None,
        compiled_agent: Any | None = None,
    ) -> None:
        self.api_key: str = api_key or get_openai_api_key()
        self.compiled: Any = (
            compiled_agent
            if compiled_agent is not None
            else build_agent(self.api_key)
        )
        self._callbacks: list[BaseCallbackHandler] = [ToolCallLogger()]

    def _build_context_messages(self) -> list[BaseMessage]:
        """Build a message list from memory (summary + recent history)."""
        messages: list[BaseMessage] = []

        summary = memory_store.get_summary()
        if summary:
            messages.append(
                SystemMessage(content=f"Резюме прошлого диалога: {summary}")
            )

        recent = memory_store.get_recent_messages()
        for item in recent[-_HISTORY_CONTEXT_LIMIT:]:
            if item["role"] == "user":
                messages.append(HumanMessage(content=item["content"]))
            else:
                messages.append(AIMessage(content=item["content"]))
        return messages

    def run(self, user_message: str) -> str:
        """Process a user message: run the tool-calling loop and save memory."""
        if not user_message or not user_message.strip():
            return "Сообщение пустое."

        logger.info("Запуск обработки сообщения")

        messages = self._build_context_messages()
        messages.append(HumanMessage(content=user_message))

        try:
            result = self.compiled.invoke(
                {"messages": messages},
                config={"callbacks": self._callbacks},
            )
        except Exception as e:  # noqa: BLE001 — surface a clean message
            logger.error("Ошибка вызова LLM-агента: %s", e.__class__.__name__)
            return (
                "Не удалось получить ответ от модели. Проверьте настройки "
                ".env и доступ к интернету."
            )

        answer = _extract_answer(result)
        if not answer:
            return "Не удалось сформировать ответ."

        # Store only sanitised user message and final answer.
        memory_store.add_message("user", user_message)
        memory_store.add_message("assistant", answer)
        logger.info("Память сохранена")
        return answer


# ---------------------------------------------------------------------------
# Result parsing
# ---------------------------------------------------------------------------
def _extract_answer(result: Any) -> str:
    """Extract the final assistant text answer from the agent result."""
    if not isinstance(result, dict):
        return ""
    for message in reversed(result.get("messages", [])):
        if not isinstance(message, AIMessage) or not message.content:
            continue
        content = message.content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("text"):
                    parts.append(str(block["text"]))
                elif isinstance(block, str):
                    parts.append(block)
            content = "".join(parts)
        return str(content)
    return ""