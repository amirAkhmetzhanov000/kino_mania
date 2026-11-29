# AGENTS.md — Правила работы с репозиторием «Киноманьяк»

## Архитектура проекта
- `models.py` — Pydantic-схемы (`Filters`, `FilmPick`, `Recommendation`, `LogMessage`).
- `kino.py` — ядро подбора (`pick(client, model, query, films)`, фильтрация кодом, логирование в `calls.jsonl`). **При импорте ничего не запускает.**
- `dialog.py` — чистая логика диалогового состояния (`DialogSession`: уточнение `clarify`, «Ещё» без повторов, постоянные исключения «уже смотрел ...»). Не зависит от Telegram SDK и тестируется без сети.
- `bot.py` — тонкая обёртка Telegram-бота (`python-telegram-bot`) поверх `DialogSession` и `kino.py`, по умолчанию на локальной `qwen3.5:4b` через Ollama.
- `check.py` — прогон набора `queries.json` (включая `--runs 5` для оценки надёжности `5/5` и бенчмарк нескольких моделей).
- `show.py` — сводка по `calls.jsonl` (раздельно запросы и вызовы `filters`/`choice`, исходы, токены, время, цена).
- `tests/` — модульные тесты `pytest` строго на заглушках, без обращений к Ollama/OpenAI/Telegram.

## Жёсткие правила контракта
1. `pick(client, model, query, films)` работает только с переданными аргументами, сама `films.json` не читает, сама печатает показанные фильмы из `films` и возвращает `(outcome, ids)`.
2. При любом исходе кроме `"ok"` (включая `"no_match"`, `"clarify"`, `"invalid"`, `"refusal"`, `"length"`, `"no_connection"`, `"error_<код>"`) список `ids` обязан быть пустым `[]`.
3. В `Recommendation` поля `status`, `reason`, `picks` обязательны; любые дополнительные поля (`question`) обязаны иметь значение по умолчанию (`None`).
4. `FilmPick.film_id` остаётся обычной строкой (`str`, без `Literal`), чтобы честно замерять чужие `id` до проверки кодом.
5. Никаких API-ключей и `TELEGRAM_BOT_TOKEN` в репозитории и истории коммитов — только в локальном `.env` (в `.gitignore`), а шаблоны — в `.env.example`.

## Процесс разработки (лекция 5)
1. Сначала обновлять `SPEC.md` (в формате EARS) и `PLAN.md`.
2. Сначала писать и коммитить тесты (`tests/`) для новой функциональности (RED), затем реализацию (GREEN).
3. Перед каждым коммитом прогонять:
   ```bash
   uv run pytest -v
   ```
4. Журнал `calls.jsonl` и метрики в `README.md` обновлять только настоящими запусками `check.py`, `show.py` и `memory_test.py`.
