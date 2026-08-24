"""Autonomous tests for agent.agent — no network, no OpenAI calls, no .env.

The compiled agent and the ChatOpenAI model are mocked, so no real API
requests are ever made.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import agent.agent as agent_mod
import agent.memory as mem
from agent.agent import Agent, _extract_answer
from agent.prompts import FULL_SYSTEM_PROMPT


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


def _make_agent_with_mock(result: dict | None = None) -> tuple[Agent, MagicMock]:
    """Create an Agent backed by a mock compiled graph."""
    compiled = MagicMock()
    compiled.invoke.return_value = result or {
        "messages": [AIMessage(content="Ответ агента")]
    }
    agent = Agent(api_key="test-key", compiled_agent=compiled)
    return agent, compiled


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------
def test_tools_have_russian_descriptions():
    """All tools are registered with Russian descriptions."""
    tools = agent_mod._make_tools()
    assert len(tools) == 9

    names = {t.name for t in tools}
    assert names == {
        "web_search",
        "get_weather",
        "get_crypto_price",
        "get_exchange_rate",
        "file_read",
        "file_write",
        "generate_qr_code",
        "run_safe_command",
        "save_user_preference",
    }

    for t in tools:
        assert t.description
        assert any("\u0400" <= ch <= "\u04FF" for ch in t.description)


@patch("agent.agent.ChatOpenAI")
@patch("agent.agent.create_agent")
def test_build_agent_uses_env_config(mock_create_agent, mock_chat):
    """build_agent wires model and tools from the environment config."""
    mock_create_agent.return_value = "compiled-graph"

    result = agent_mod.build_agent("test-key")

    assert result == "compiled-graph"

    mock_chat.assert_called_once_with(
        api_key="test-key",
        base_url=agent_mod.get_openai_base_url(),
        model=agent_mod.get_openai_model(),
        temperature=agent_mod.get_temperature(),
    )

    kwargs = mock_create_agent.call_args.kwargs
    assert "tools" in kwargs
    assert len(kwargs["tools"]) == 9
    assert kwargs["system_prompt"] == FULL_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Agent.run
# ---------------------------------------------------------------------------
def test_agent_run_saves_memory():
    """run() stores sanitised user message and final answer."""
    agent, compiled = _make_agent_with_mock()

    answer = agent.run("Привет")

    assert answer == "Ответ агента"

    msgs = mem.get_recent_messages()
    assert len(msgs) == 2
    assert msgs[0] == {"role": "user", "content": "Привет"}
    assert msgs[1] == {"role": "assistant", "content": "Ответ агента"}

    # The last input message is the current user request.
    input_messages = compiled.invoke.call_args.args[0]["messages"]
    assert isinstance(input_messages[-1], HumanMessage)
    assert input_messages[-1].content == "Привет"


def test_agent_includes_memory_context():
    """run() passes recent history from memory as context."""
    mem.add_message("user", "прошлый вопрос")
    mem.add_message("assistant", "прошлый ответ")

    agent, compiled = _make_agent_with_mock()
    agent.run("новый вопрос")

    input_messages = compiled.invoke.call_args.args[0]["messages"]
    assert len(input_messages) == 3
    assert isinstance(input_messages[0], HumanMessage)
    assert input_messages[0].content == "прошлый вопрос"
    assert isinstance(input_messages[1], AIMessage)
    assert input_messages[1].content == "прошлый ответ"
    assert input_messages[2].content == "новый вопрос"


def test_agent_includes_summary_in_context():
    """run() passes the conversation summary as a SystemMessage."""
    mem.set_summary("обсуждали проект Топресс")

    agent, compiled = _make_agent_with_mock()
    agent.run("продолжим")

    input_messages = compiled.invoke.call_args.args[0]["messages"]
    assert isinstance(input_messages[0], SystemMessage)
    assert "Топресс" in input_messages[0].content


def test_agent_run_redacts_secret_in_memory():
    """A secret in the user message never reaches memory in plain text."""
    secret = "Мой ключ sk-abcdefghijklmnopqrstuvwxyz1234567890abc"
    agent, _ = _make_agent_with_mock()

    agent.run(secret)

    msgs = mem.get_recent_messages()
    assert "sk-abc" not in msgs[0]["content"]
    assert "[REDACTED]" in msgs[0]["content"]


def test_agent_run_clean_error_without_traceback():
    """A failed LLM call returns a clean message and saves nothing."""
    agent, compiled = _make_agent_with_mock()
    compiled.invoke.side_effect = Exception("boom")

    answer = agent.run("вопрос")

    assert "не удалось" in answer.lower()
    assert "Traceback" not in answer
    assert mem.get_recent_messages() == []


def test_agent_run_empty_message():
    """Empty messages are rejected without calling the model."""
    agent, compiled = _make_agent_with_mock()

    answer = agent.run("   ")

    assert answer == "Сообщение пустое."
    compiled.invoke.assert_not_called()


# ---------------------------------------------------------------------------
# Result parsing
# ---------------------------------------------------------------------------
def test_extract_answer_skips_tool_calls():
    """The final AIMessage with content is extracted."""
    result = {
        "messages": [
            HumanMessage(content="вопрос"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_weather",
                        "args": {"city": "Москва"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="финальный ответ"),
        ]
    }
    assert _extract_answer(result) == "финальный ответ"


def test_extract_answer_empty_result():
    """Empty results produce an empty string."""
    assert _extract_answer({"messages": []}) == ""
    assert _extract_answer("not a dict") == ""