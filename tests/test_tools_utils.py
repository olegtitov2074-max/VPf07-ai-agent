"""Autonomous tests for agent.tools utilities — no network, no .env, no OpenAI.

All file operations use tmp_path. API calls are mocked. No subprocess
is actually executed. No QR files are created on disk.
"""

from __future__ import annotations

import json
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


@pytest.fixture(autouse=True)
def _isolated_memory(tmp_path: Path):
    """Redirect memory.json to a temporary directory for every test."""
    old_path = tools.memory_store._memory_path
    old_limit = tools.memory_store._memory_limit
    tools.memory_store._memory_path = tmp_path / "memory.json"
    tools.memory_store._memory_limit = None
    yield
    tools.memory_store._memory_path = old_path
    tools.memory_store._memory_limit = old_limit


def _mock_response(
    status_code: int = 200,
    json_data: dict | None = None,
) -> MagicMock:
    """Create a mock requests.Response object."""
    m = MagicMock()
    m.status_code = status_code
    m.json.return_value = json_data or {}
    if status_code >= 400:
        m.raise_for_status.side_effect = requests.exceptions.HTTPError(
            f"HTTP {status_code}"
        )
    else:
        m.raise_for_status.return_value = None
    return m


# ---------------------------------------------------------------------------
# 1. Allowed and forbidden extensions
# ---------------------------------------------------------------------------
def test_allowed_extensions():
    """Allowed write extensions are accepted."""
    for ext in (".txt", ".md", ".json", ".csv"):
        p = Path(f"file{ext}")
        assert tools.is_allowed_write_extension(p) is True


def test_forbidden_extensions():
    """Forbidden write extensions are rejected."""
    for ext in (".env", ".py", ".ps1", ".bat", ".cmd", ".exe"):
        p = Path(f"file{ext}")
        assert tools.is_allowed_write_extension(p) is False


# ---------------------------------------------------------------------------
# 2. file_write creates .txt
# ---------------------------------------------------------------------------
def test_file_write_creates_txt():
    """file_write creates a .txt file in workspace."""
    result = tools.file_write("notes.txt", "Привет, мир!")
    assert result["ok"] is True
    assert result["data"]["chars_written"] == len("Привет, мир!")

    written = (tools._workspace_dir / "notes.txt").read_text(encoding="utf-8")
    assert written == "Привет, мир!"


# ---------------------------------------------------------------------------
# 3. file_write does not overwrite without overwrite=True
# ---------------------------------------------------------------------------
def test_file_write_no_overwrite():
    """file_write refuses to overwrite without overwrite=True."""
    tools.file_write("existing.txt", "original")
    result = tools.file_write("existing.txt", "new content")
    assert result["ok"] is False
    assert "существует" in result["error"].lower()

    # Original content preserved
    written = (tools._workspace_dir / "existing.txt").read_text(encoding="utf-8")
    assert written == "original"


# ---------------------------------------------------------------------------
# 4. file_read reads allowed file
# ---------------------------------------------------------------------------
def test_file_read():
    """file_read reads a .txt file from workspace."""
    (tools._workspace_dir / "data.txt").write_text("содержимое", encoding="utf-8")
    result = tools.file_read("data.txt")
    assert result["ok"] is True
    assert result["data"]["content"] == "содержимое"
    assert result["data"]["truncated"] is False


# ---------------------------------------------------------------------------
# 5. JSON read formatted
# ---------------------------------------------------------------------------
def test_file_read_json_formatted():
    """JSON files are pretty-printed when read."""
    raw_json = '{"b":2,"a":1}'
    (tools._workspace_dir / "config.json").write_text(raw_json, encoding="utf-8")
    result = tools.file_read("config.json")
    assert result["ok"] is True
    # Pretty-printed JSON should have newlines and indentation
    assert "\n" in result["data"]["content"]
    parsed = json.loads(result["data"]["content"])
    assert parsed == {"a": 1, "b": 2}


# ---------------------------------------------------------------------------
# 6. Coin and currency normalization
# ---------------------------------------------------------------------------
def test_normalize_coin():
    """Coin names are normalized to lowercase."""
    assert tools.normalize_coin("Bitcoin") == "bitcoin"
    assert tools.normalize_coin(" ETHEREUM ") == "ethereum"
    assert tools.normalize_crypto_currency("USD") == "usd"
    assert tools.normalize_crypto_currency(" RUB ") == "rub"


# ---------------------------------------------------------------------------
# 7. Fiat currency normalization
# ---------------------------------------------------------------------------
def test_normalize_fiat_currency():
    """Fiat currencies are normalized to uppercase."""
    assert tools.normalize_fiat_currency("eur") == "EUR"
    assert tools.normalize_fiat_currency(" rub ") == "RUB"
    assert tools.normalize_fiat_currency("UsD") == "USD"


# ---------------------------------------------------------------------------
# 8. QR filename gets .png
# ---------------------------------------------------------------------------
@patch("agent.tools.qrcode.QRCode")
def test_qr_filename_gets_png(mock_qr_class):
    """QR code filename is normalised to .png."""
    mock_instance = MagicMock()
    mock_qr_class.return_value = mock_instance
    mock_instance.make_image.return_value = MagicMock()

    # No extension
    result = tools.generate_qr_code("test data", "code")
    assert result["ok"] is True
    assert result["data"]["path"].endswith(".png")

    # Different extension
    result = tools.generate_qr_code("test data", "image.jpg")
    assert result["ok"] is True
    assert result["data"]["path"].endswith(".png")
    assert ".jpg" not in result["data"]["path"]


# ---------------------------------------------------------------------------
# 9. Command allowlist
# ---------------------------------------------------------------------------
@patch("agent.tools.subprocess.run")
def test_command_allowlist_accepts_exact(mock_run):
    """Allowed commands are accepted; disallowed are rejected."""
    mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")

    for cmd in ("python --version", "dir", "where python"):
        result = tools.run_safe_command(cmd)
        assert result["ok"] is True, f"Command should be allowed: {cmd}"


def test_command_allowlist_rejects_unknown():
    """Unknown commands are rejected."""
    for cmd in ("ls -la", "echo hello", "rm -rf /", "whoami"):
        result = tools.run_safe_command(cmd)
        assert result["ok"] is False
        assert "не входит" in result["error"]


# ---------------------------------------------------------------------------
# 10. Mock API responses — Open-Meteo, CoinGecko, Frankfurter
# ---------------------------------------------------------------------------
@patch("agent.tools.requests.get")
def test_parse_open_meteo(mock_get):
    """Weather data is parsed correctly from mock Open-Meteo response."""
    mock_get.side_effect = [
        _mock_response(200, {
            "results": [{
                "name": "Moscow",
                "country": "Russia",
                "latitude": 55.75,
                "longitude": 37.62,
            }]
        }),
        _mock_response(200, {
            "current": {
                "temperature_2m": 15.2,
                "wind_speed_10m": 3.5,
                "weather_code": 0,
                "time": "2024-01-15T12:00",
            }
        }),
    ]

    result = tools.get_weather("Moscow")
    assert result["ok"] is True
    assert result["data"]["city"] == "Moscow"
    assert result["data"]["country"] == "Russia"
    assert result["data"]["temperature"] == 15.2
    assert result["data"]["wind_speed"] == 3.5
    assert result["data"]["weather_code"] == 0
    assert result["data"]["description"] == "Ясно"
    assert result["data"]["time"] == "2024-01-15T12:00"


@patch("agent.tools.requests.get")
def test_parse_coingecko(mock_get):
    """Crypto price is parsed correctly from mock CoinGecko response."""
    mock_get.return_value = _mock_response(200, {
        "bitcoin": {"usd": 45000.5}
    })

    result = tools.get_crypto_price("bitcoin", "usd")
    assert result["ok"] is True
    assert result["data"]["coin"] == "bitcoin"
    assert result["data"]["currency"] == "usd"
    assert result["data"]["price"] == 45000.5


@patch("agent.tools.requests.get")
def test_parse_frankfurter(mock_get):
    """Exchange rate is parsed correctly from mock Frankfurter response."""
    mock_get.return_value = _mock_response(200, {
        "base": "EUR",
        "date": "2024-01-15",
        "rates": {"USD": 1.0886}
    })

    result = tools.get_exchange_rate("EUR", "USD")
    assert result["ok"] is True
    assert result["data"]["base_currency"] == "EUR"
    assert result["data"]["target_currency"] == "USD"
    assert result["data"]["rate"] == 1.0886
    assert result["data"]["date"] == "2024-01-15"


# ---------------------------------------------------------------------------
# Bonus: web search mock
# ---------------------------------------------------------------------------
@patch("agent.tools.DDGS")
def test_web_search_mock(mock_ddgs_class):
    """Web search returns structured results from mock DDGS."""
    mock_instance = MagicMock()
    mock_ddgs_class.return_value.__enter__.return_value = mock_instance
    mock_ddgs_class.return_value.__exit__.return_value = None
    mock_instance.text.return_value = [
        {"title": "Python 3.12", "body": "New features", "href": "https://python.org"},
    ]

    result = tools.web_search("Python 3.12")
    assert result["ok"] is True
    assert result["data"]["count"] == 1
    assert result["data"]["results"][0]["title"] == "Python 3.12"
    assert result["data"]["results"][0]["url"] == "https://python.org"


# ---------------------------------------------------------------------------
# 11. User preference tool
# ---------------------------------------------------------------------------
def test_save_user_preference_saves_neutral_value():
    """save_user_preference stores a neutral preference in the profile."""
    result = tools.save_user_preference("interest", "проект Топресс")
    assert result["ok"] is True
    assert result["data"]["key"] == "interest"

    profile = tools.memory_store.get_profile()
    assert profile["interest"] == "проект Топресс"


def test_save_user_preference_rejects_unsafe():
    """save_user_preference rejects secret-like keys and values."""
    result = tools.save_user_preference("password", "123456")
    assert result["ok"] is False

    result = tools.save_user_preference("interest", "sk-abcdefghijklmnopqrstuvwxyz1234567890abc")
    assert result["ok"] is False

    assert tools.memory_store.get_profile() == {}
