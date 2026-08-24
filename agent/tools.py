"""Safe tools for the VPf07 AI-agent (iteration 2).

Each tool returns a structured dict:

    {"ok": True, "data": {...}, "error": None}
    {"ok": False, "data": None, "error": "message"}

No LLM integration yet — these are standalone Python functions.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import qrcode
import requests

from agent import memory as memory_store
from agent.config import get_project_root, get_workspace_dir
from agent.path_utils import (
    WorkspacePathError,
    ensure_workspace_parent,
    is_allowed_write_extension,
    resolve_workspace_path,
)

try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover
    DDGS = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Module-level workspace override (for testing)
# ---------------------------------------------------------------------------
_workspace_dir: Path | None = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_MAX_FILE_SIZE: int = 1_048_576  # 1 MB
_MAX_READ_LENGTH: int = 12_000
_MAX_QR_TEXT_LENGTH: int = 2_000
_TIMEOUT: int = 10

_WMO_CODES: dict[int, str] = {
    0: "Ясно",
    1: "Преимущественно ясно",
    2: "Переменная облачность",
    3: "Пасмурно",
    45: "Туман",
    48: "Изморозь",
    51: "Слабая морось",
    53: "Умеренная морось",
    55: "Сильная морось",
    56: "Ледяная морось",
    57: "Сильная ледяная морось",
    61: "Небольшой дождь",
    63: "Умеренный дождь",
    65: "Сильный дождь",
    66: "Ледяной дождь",
    67: "Сильный ледяной дождь",
    71: "Небольшой снег",
    73: "Умеренный снег",
    75: "Сильный снег",
    77: "Снежные зёрна",
    80: "Небольшой ливень",
    81: "Умеренный ливень",
    82: "Сильный ливень",
    85: "Небольшой снег с дождём",
    86: "Сильный снег с дождём",
    95: "Гроза",
    96: "Гроза с небольшим градом",
    99: "Гроза с сильным градом",
}

_ALLOWED_COMMANDS: dict[str, list[str]] = {
    "python --version": ["python", "--version"],
    "python -m pip --version": ["python", "-m", "pip", "--version"],
    "dir": ["cmd", "/c", "dir"],
    "where python": ["where", "python"],
}

_SUPPORTED_COINS: frozenset[str] = frozenset(
    {"bitcoin", "ethereum", "litecoin"}
)
_SUPPORTED_CRYPTO_CURRENCIES: frozenset[str] = frozenset(
    {"usd", "eur", "rub"}
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _get_ws() -> Path:
    """Return the active workspace directory (overridable in tests)."""
    if _workspace_dir is not None:
        return _workspace_dir
    return get_workspace_dir()


def _ok(data: dict[str, Any]) -> dict[str, Any]:
    """Build a success result."""
    return {"ok": True, "data": data, "error": None}


def _err(message: str) -> dict[str, Any]:
    """Build an error result."""
    return {"ok": False, "data": None, "error": message}


# ---------------------------------------------------------------------------
# Normalization helpers (pure, testable without network)
# ---------------------------------------------------------------------------
def normalize_coin(coin: str) -> str:
    """Normalize a cryptocurrency name to lowercase."""
    return coin.strip().lower()


def normalize_crypto_currency(currency: str) -> str:
    """Normalize a crypto target currency to lowercase."""
    return currency.strip().lower()


def normalize_fiat_currency(currency: str) -> str:
    """Normalize a fiat currency code to uppercase."""
    return currency.strip().upper()


# ---------------------------------------------------------------------------
# File tools
# ---------------------------------------------------------------------------
def file_read(relative_path: str) -> dict[str, Any]:
    """Read a file from the workspace directory.

    Supports ``.txt``, ``.md``, ``.json``, ``.csv``. Files larger than 1 MB
    are rejected. Output is limited to 12 000 characters.

    Returns a structured dict with ``path``, ``content``, ``truncated``
    and ``size`` on success.
    """
    try:
        resolved = resolve_workspace_path(relative_path, _get_ws())
    except WorkspacePathError as e:
        return _err(str(e))

    if not is_allowed_write_extension(resolved):
        return _err("Чтение этого типа файла не поддерживается.")

    if not resolved.exists():
        return _err("Файл не найден.")

    if not resolved.is_file():
        return _err("Указанный путь не является файлом.")

    try:
        size = resolved.stat().st_size
        if size > _MAX_FILE_SIZE:
            return _err("Файл превышает 1 MB.")
        raw = resolved.read_text(encoding="utf-8")
    except OSError as e:
        return _err(f"Ошибка чтения файла: {e}")

    # Pretty-print JSON
    if resolved.suffix.lower() == ".json":
        try:
            parsed = json.loads(raw)
            raw = json.dumps(parsed, ensure_ascii=False, indent=2)
        except (json.JSONDecodeError, ValueError):
            pass  # Return raw text if JSON is invalid

    truncated = False
    if len(raw) > _MAX_READ_LENGTH:
        raw = raw[:_MAX_READ_LENGTH]
        truncated = True

    return _ok({
        "path": relative_path,
        "content": raw,
        "truncated": truncated,
        "size": size,
    })


def file_write(
    relative_path: str,
    content: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write *content* to a file in the workspace directory.

    Only ``.txt``, ``.md``, ``.json``, ``.csv`` are allowed. Content is
    limited to 1 MB. Existing files are not overwritten unless
    *overwrite* is ``True``.

    Returns a structured dict with ``path`` and ``chars_written``.
    """
    try:
        resolved = resolve_workspace_path(relative_path, _get_ws())
    except WorkspacePathError as e:
        return _err(str(e))

    if not is_allowed_write_extension(resolved):
        return _err("Запись этого типа файла не поддерживается.")

    if len(content) > _MAX_FILE_SIZE:
        return _err("Содержимое превышает 1 MB.")

    if resolved.exists() and not overwrite:
        return _err(
            "Файл уже существует. Используйте overwrite=True для перезаписи."
        )

    try:
        ensure_workspace_parent(resolved)
        resolved.write_text(content, encoding="utf-8")
    except OSError as e:
        return _err(f"Ошибка записи файла: {e}")

    return _ok({
        "path": relative_path,
        "chars_written": len(content),
    })


# ---------------------------------------------------------------------------
# QR code
# ---------------------------------------------------------------------------
def generate_qr_code(
    text: str,
    filename: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate a QR code PNG file in the workspace directory.

    The *filename* is normalised to end with ``.png``. Text is limited
    to 2 000 characters. Path traversal is rejected.
    """
    if not text or not text.strip():
        return _err("Текст для QR-кода не может быть пустым.")

    if len(text) > _MAX_QR_TEXT_LENGTH:
        return _err(f"Текст превышает {_MAX_QR_TEXT_LENGTH} символов.")

    # Normalise filename to .png
    p = Path(filename)
    if p.suffix.lower() != ".png":
        if p.suffix:
            filename = str(p.with_suffix(".png"))
        else:
            filename = str(p) + ".png"

    try:
        resolved = resolve_workspace_path(filename, _get_ws())
    except WorkspacePathError as e:
        return _err(str(e))

    if resolved.exists() and not overwrite:
        return _err(
            "Файл уже существует. Используйте overwrite=True для перезаписи."
        )

    try:
        ensure_workspace_parent(resolved)
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=10,
            border=4,
        )
        qr.add_data(text)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        img.save(str(resolved))
    except Exception as e:
        return _err(f"Ошибка генерации QR-кода: {e}")

    return _ok({
        "path": filename,
        "text_length": len(text),
    })


# ---------------------------------------------------------------------------
# Safe commands
# ---------------------------------------------------------------------------
def run_safe_command(command: str) -> dict[str, Any]:
    """Run a safe diagnostic command from the allowlist.

    Allowed commands (exact match only):
    - ``python --version``
    - ``python -m pip --version``
    - ``dir``
    - ``where python``

    Uses ``subprocess.run`` with ``shell=False``, ``timeout=10``.
    """
    command = command.strip()

    if command not in _ALLOWED_COMMANDS:
        return _err(
            "Команда не входит в список разрешённых безопасных действий."
        )

    args = _ALLOWED_COMMANDS[command]

    try:
        result = subprocess.run(
            args,
            shell=False,
            timeout=_TIMEOUT,
            cwd=str(get_project_root()),
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return _err("Команда превысила время ожидания.")
    except OSError as e:
        return _err(f"Ошибка выполнения команды: {e}")

    output = (result.stdout or "") + (result.stderr or "")
    return _ok({
        "command": command,
        "returncode": result.returncode,
        "output": output.strip()[:2000],
    })


# ---------------------------------------------------------------------------
# Weather — Open-Meteo
# ---------------------------------------------------------------------------
def get_weather(city: str) -> dict[str, Any]:
    """Get current weather for *city* via Open-Meteo.

    First resolves coordinates via the Geocoding API, then fetches the
    current forecast. Returns city name, country, temperature, wind
    speed, weather code, description and observation time.
    """
    if not city or not city.strip():
        return _err("Город не указан.")

    city = city.strip()

    # Step 1 — Geocoding
    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": city,
                "count": 1,
                "language": "ru",
                "format": "json",
            },
            timeout=_TIMEOUT,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
    except requests.exceptions.Timeout:
        return _err("Превышено время ожидания при поиске города.")
    except requests.exceptions.RequestException as e:
        return _err(f"Ошибка сети при поиске города: {e}")

    results = geo_data.get("results", [])
    if not results:
        return _err(f"Город '{city}' не найден.")

    geo = results[0]
    lat = geo.get("latitude")
    lon = geo.get("longitude")
    city_name = geo.get("name", city)
    country = geo.get("country", "")

    if lat is None or lon is None:
        return _err("Не удалось получить координаты города.")

    # Step 2 — Forecast
    try:
        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,wind_speed_10m,weather_code",
            },
            timeout=_TIMEOUT,
        )
        weather_resp.raise_for_status()
        weather_data = weather_resp.json()
    except requests.exceptions.Timeout:
        return _err("Превышено время ожидания при запросе погоды.")
    except requests.exceptions.RequestException as e:
        return _err(f"Ошибка сети при запросе погоды: {e}")

    current = weather_data.get("current", {})
    weather_code = current.get("weather_code")
    description = _WMO_CODES.get(weather_code, f"Код {weather_code}")

    return _ok({
        "city": city_name,
        "country": country,
        "temperature": current.get("temperature_2m"),
        "wind_speed": current.get("wind_speed_10m"),
        "weather_code": weather_code,
        "description": description,
        "time": current.get("time"),
    })


# ---------------------------------------------------------------------------
# Crypto price — CoinGecko
# ---------------------------------------------------------------------------
def get_crypto_price(
    coin: str,
    currency: str = "usd",
) -> dict[str, Any]:
    """Get the price of *coin* in *currency* via CoinGecko.

    Supports bitcoin, ethereum, litecoin. Currencies: usd, eur, rub.
    """
    coin = normalize_coin(coin)
    currency = normalize_crypto_currency(currency)

    if not coin:
        return _err("Монета не указана.")

    if coin not in _SUPPORTED_COINS:
        return _err(
            f"Монета '{coin}' не поддерживается. "
            f"Доступные: {', '.join(sorted(_SUPPORTED_COINS))}."
        )

    if currency not in _SUPPORTED_CRYPTO_CURRENCIES:
        return _err(
            f"Валюта '{currency}' не поддерживается. "
            f"Доступные: {', '.join(sorted(_SUPPORTED_CRYPTO_CURRENCIES))}."
        )

    try:
        resp = requests.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": coin, "vs_currencies": currency},
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.Timeout:
        return _err("Превышено время ожидания при запросе курса.")
    except requests.exceptions.RequestException as e:
        return _err(f"Ошибка сети при запросе курса: {e}")

    price = data.get(coin, {}).get(currency)
    if price is None:
        return _err("Не удалось получить цену для указанной пары.")

    return _ok({
        "coin": coin,
        "currency": currency,
        "price": price,
    })


# ---------------------------------------------------------------------------
# Exchange rate — Frankfurter
# ---------------------------------------------------------------------------
def get_exchange_rate(
    base_currency: str,
    target_currency: str,
) -> dict[str, Any]:
    """Get the exchange rate from *base_currency* to *target_currency*.

    Uses the free Frankfurter API. Currencies are normalised to
    uppercase.
    """
    base = normalize_fiat_currency(base_currency)
    target = normalize_fiat_currency(target_currency)

    if not base or not target:
        return _err("Валюты не указаны.")

    if base == target:
        return _err("Базовая и целевая валюты совпадают.")

    try:
        resp = requests.get(
            "https://api.frankfurter.app/latest",
            params={"from": base, "to": target},
            timeout=_TIMEOUT,
        )

        if resp.status_code == 404:
            return _err("Валюта не найдена или не поддерживается.")

        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.Timeout:
        return _err("Превышено время ожидания при запросе курса.")
    except requests.exceptions.RequestException as e:
        return _err(f"Ошибка сети при запросе курса: {e}")

    rate = data.get("rates", {}).get(target)
    if rate is None:
        return _err("Не удалось получить курс для указанной пары.")

    return _ok({
        "base_currency": base,
        "target_currency": target,
        "rate": rate,
        "date": data.get("date", ""),
    })


# ---------------------------------------------------------------------------
# User preferences
# ---------------------------------------------------------------------------
def save_user_preference(key: str, value: str) -> dict[str, Any]:
    """Save a neutral user preference in the memory profile.

    Secret-like keys and values are rejected by the memory layer.
    Returns ``{"ok": True, "data": {"key": ...}}`` on success.
    """
    if not key or not key.strip():
        return _err("Ключ предпочтения не указан.")

    if not value or not value.strip():
        return _err("Значение предпочтения не указано.")

    stored = memory_store.set_profile_value(key.strip(), value.strip())
    if not stored:
        return _err(
            "Предпочтение не сохранено: небезопасные ключ или значение."
        )

    return _ok({
        "key": key.strip(),
        "value_length": len(value.strip()),
    })


# ---------------------------------------------------------------------------
# Web search — DuckDuckGo
# ---------------------------------------------------------------------------
def web_search(
    query: str,
    max_results: int = 5,
) -> dict[str, Any]:
    """Search the web via DuckDuckGo (ddgs library).

    Returns up to *max_results* (1–5) results with ``title``,
    ``snippet`` and ``url``.
    """
    if not query or not query.strip():
        return _err("Поисковый запрос не указан.")

    # Clamp to 1–5
    max_results = max(1, min(5, max_results))

    if DDGS is None:
        return _err("Поиск недоступен: библиотека ddgs не установлена.")

    try:
        results: list[dict[str, str]] = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "snippet": r.get("body", r.get("snippet", "")),
                    "url": r.get("href", r.get("url", "")),
                })
                if len(results) >= max_results:
                    break
    except Exception as e:
        return _err(f"Поиск недоступен: {e}")

    if not results:
        return _ok({"results": [], "count": 0})

    return _ok({
        "results": results[:max_results],
        "count": len(results[:max_results]),
    })
