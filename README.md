# VPf07 AI-агент

Локальный AI-агент для домашнего задания VPf07. Агент использует LLM через
ProxyAPI, сам выбирает доступные инструменты, получает актуальные данные,
работает с файлами и сохраняет локальную историю диалога.

## Возможности

- веб-поиск через DuckDuckGo;
- текущая погода для города через Open-Meteo;
- курс криптовалют через CoinGecko;
- курс обычных валют через Frankfurter API;
- безопасное чтение и запись файлов внутри `workspace`;
- генерация QR-кодов;
- ограниченный безопасный запуск диагностических команд;
- память в `memory.json`;
- CLI-интерфейс;
- Telegram-бот с командами `/start`, `/help`, `/memory` и `/clear`.

## Инструменты агента

| Инструмент | Назначение | Источник / ограничение |
|-----------|-----------|------------------------|
| `web_search` | Поиск актуальной информации | DuckDuckGo, до 5 результатов |
| `get_weather` | Текущая погода в городе | Open-Meteo, temperature + wind + weather code |
| `get_crypto_price` | Курс криптовалюты | CoinGecko: bitcoin, ethereum, litecoin |
| `get_exchange_rate` | Курс обычных валют | Frankfurter API, без ключа |
| `file_read` | Чтение файлов | только `.txt`, `.md`, `.json`, `.csv` внутри workspace |
| `file_write` | Запись файлов | только разрешённые расширения, без перезаписи по умолчанию |
| `generate_qr_code` | QR-код в PNG | только внутри workspace |
| `run_safe_command` | Диагностика окружения | строгий allowlist: `python --version`, `python -m pip --version`, `dir`, `where python` |
| `save_user_preference` | Сохранение нейтральных предпочтений | память `memory.json`, секреты отклоняются |

## Архитектура

```text
Пользователь
↓
LLM-агент через ProxyAPI
↓
Выбор инструмента LangChain
├── поиск
├── погода
├── криптовалюты
├── валюты
├── файлы
├── QR-коды
├── безопасные команды
└── память
↓
Ответ пользователю + сохранение истории
```

## Память

- `memory.json` хранит недавнюю историю диалога и нейтральные предпочтения
  пользователя;
- секреты и токены санитизируются (заменяются на `[REDACTED]`);
- команда `/clear` очищает память;
- `memory.json` не публикуется в Git;
- Telegram-версия использует ту же локальную память.

## Установка

```powershell
git clone https://github.com/olegtitov2074-max/VPf07-ai-agent.git
cd VPf07-ai-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## Настройка ProxyAPI

```env
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.proxyapi.ru/openai/v1
OPENAI_MODEL=gpt-3.5-turbo
TEMPERATURE=0.2
```

> `OPENAI_BASE_URL` должен содержать базовый URL без `/chat/completions`.
> SDK добавляет нужный путь автоматически.

## Запуск

CLI-интерфейс:

```powershell
python run.py
```

Telegram-бот (polling):

```powershell
python run_bot.py
```

Для Telegram-бота в `.env` дополнительно нужны `BOT_TOKEN` и (опционально)
`ADMIN_CHAT_ID` — при его задании бот отвечает только указанному пользователю.

## Команды

```text
/help
/memory
/clear
/exit
```

## Тестирование

```powershell
python -m compileall . -q
pytest -q
```

Результат:

```text
71 passed
```

## Безопасность и ограничения

- агент не выполняет произвольные команды терминала — только строгий
  allowlist с `shell=False`;
- операции с файлами ограничены папкой `workspace`;
- внешние API требуют интернет;
- API могут иметь лимиты и быть временно недоступны;
- `.env`, `memory.json` и содержимое `workspace` не публикуются в Git;
- проект учебный.

## Автор

```text
Oleg Titov
Домашнее задание VPf07 «AI-агенты»
Курс AI-консалтинг
```
