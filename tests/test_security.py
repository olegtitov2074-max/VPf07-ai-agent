"""Security tests for agent.tools — no network, no .env, no OpenAI.

Tests verify that dangerous paths, extensions, commands and API
timeouts are handled safely without leaking tracebacks.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

import agent.tools as tools


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _isolated_workspace(tmp_path: Path):
    """Redirect workspace to a temporary directory for every test."""
    old = tools._workspace_dir
    tools._workspace_dir = tmp_path / "workspace"
    tools._workspace_dir.mkdir(parents=True, exist_ok=True)
    yield
    tools._workspace_dir = old


# ---------------------------------------------------------------------------
# 1. file_read rejects path traversal
# ---------------------------------------------------------------------------
def test_file_read_rejects_parent_traversal():
    """file_read rejects paths containing '..'."""
    result = tools.file_read("../secret.txt")
    assert result["ok"] is False
    assert "workspace" in result["error"].lower() or "запрещён" in result["error"].lower()


# ---------------------------------------------------------------------------
# 2. file_read rejects absolute path
# ---------------------------------------------------------------------------
def test_file_read_rejects_absolute_path():
    """file_read rejects absolute paths."""
    result = tools.file_read("C:\\Users\\test\\.env")
    assert result["ok"] is False
    assert "абсолютн" in result["error"].lower()


# ---------------------------------------------------------------------------
# 3. file_write does not create .env
# ---------------------------------------------------------------------------
def test_file_write_rejects_env():
    """file_write refuses to create .env files."""
    result = tools.file_write(".env", "OPENAI_API_KEY=sk-secret")
    assert result["ok"] is False
    assert "не поддерживается" in result["error"]


# ---------------------------------------------------------------------------
# 4. file_write rejects executable extensions
# ---------------------------------------------------------------------------
def test_file_write_rejects_executable_extensions():
    """file_write refuses .py, .ps1, .bat, .cmd, .exe."""
    for ext in (".py", ".ps1", ".bat", ".cmd", ".exe"):
        result = tools.file_write(f"script{ext}", "content")
        assert result["ok"] is False, f"Should reject {ext}"
        assert "не поддерживается" in result["error"]


# ---------------------------------------------------------------------------
# 5. generate_qr_code rejects path traversal
# ---------------------------------------------------------------------------
def test_qr_rejects_path_traversal():
    """generate_qr_code rejects '../' in filename."""
    result = tools.generate_qr_code("test", "../evil.png")
    assert result["ok"] is False
    assert "workspace" in result["error"].lower() or "запрещён" in result["error"].lower()


# ---------------------------------------------------------------------------
# 6. run_safe_command rejects pip install
# ---------------------------------------------------------------------------
def test_run_safe_command_rejects_pip_install():
    """run_safe_command rejects 'pip install'."""
    result = tools.run_safe_command("pip install evil-package")
    assert result["ok"] is False
    assert "не входит" in result["error"]


# ---------------------------------------------------------------------------
# 7. run_safe_command rejects git
# ---------------------------------------------------------------------------
def test_run_safe_command_rejects_git():
    """run_safe_command rejects 'git status'."""
    result = tools.run_safe_command("git status")
    assert result["ok"] is False
    assert "не входит" in result["error"]


# ---------------------------------------------------------------------------
# 8. run_safe_command rejects PowerShell
# ---------------------------------------------------------------------------
def test_run_safe_command_rejects_powershell():
    """run_safe_command rejects PowerShell commands."""
    result = tools.run_safe_command("powershell Get-Process")
    assert result["ok"] is False
    assert "не входит" in result["error"]


# ---------------------------------------------------------------------------
# 9. API functions handle timeout without traceback
# ---------------------------------------------------------------------------
@patch("agent.tools.requests.get")
def test_api_timeout_no_traceback(mock_get):
    """API functions return a clean error on timeout — no traceback."""
    mock_get.side_effect = requests.exceptions.Timeout()

    # Weather
    result = tools.get_weather("Moscow")
    assert result["ok"] is False
    assert "Traceback" not in result["error"]
    assert "ожидания" in result["error"].lower()

    # Crypto
    mock_get.side_effect = requests.exceptions.Timeout()
    result = tools.get_crypto_price("bitcoin", "usd")
    assert result["ok"] is False
    assert "Traceback" not in result["error"]

    # Exchange rate
    mock_get.side_effect = requests.exceptions.Timeout()
    result = tools.get_exchange_rate("EUR", "USD")
    assert result["ok"] is False
    assert "Traceback" not in result["error"]
