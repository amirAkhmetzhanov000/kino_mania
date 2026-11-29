# SPEC.md — Спецификация «Киноманьяк» (уровень Legendary)

Требования сформулированы в нотации **EARS** (*Easy Approach to Requirements Syntax*):
- **Ubiquitous:** `THE SYSTEM SHALL ...`
- **Event-Driven:** `WHEN <событие>, THE SYSTEM SHALL ...`
- **State-Driven:** `WHILE <состояние>, THE SYSTEM SHALL ...`
- **Unwanted Behavior:** `IF <нежелательное условие>, THEN THE SYSTEM SHALL ...`

---

## 1. Базовые гарантии каталога и контракта (Ubiquitous & Unwanted Behavior)

- **REQ-01 (Catalog Grounding):** THE SYSTEM SHALL recommend only movies whose `film_id` exists in the catalog passed to `pick(client, model, query, films)`.
- **REQ-02 (Metadata Integrity):** THE SYSTEM SHALL print movie title, year, runtime (`minutes`), and description strictly from the catalog and never from the LLM response.
- **REQ-03 (Foreign ID Rejection):** IF the LLM returns any `film_id` not present in the catalog, THEN THE SYSTEM SHALL display no movies to the user, log `outcome="invalid"` with `rejected`, and return `("invalid", [])`.
- **REQ-04 (Filter Enforcement):** WHEN the LLM extracts `Filters` (`step="filters"`), THE SYSTEM SHALL filter the catalog in Python code before step `"choice"` and re-verify every returned `film_id` against `Filters` after step `"choice"`.
- **REQ-05 (No Secrets in Repo):** THE SYSTEM SHALL load `TELEGRAM_BOT_TOKEN` and LLM settings exclusively from environment variables / `.env` and never store secrets in git.

---

## 2. Статус уточнения `clarify` в схеме выбора

- **REQ-06 (Clarify Schema):** THE SYSTEM SHALL include `"clarify"` in `Recommendation.status` (`Literal["ok", "no_match", "clarify"]`) and provide an optional field `question: str | None = None` with default `None`.
- **REQ-07 (Clarify Return Contract):** WHEN the model returns `status="clarify"`, THE SYSTEM SHALL return `("clarify", [])` (with an empty `ids` list), print a single clarifying question, and log `outcome="clarify"` to `calls.jsonl`.
- **REQ-08 (Ambiguous Query Trigger):** WHEN the user sends an ambiguous request without concrete selection criteria (e.g., «посоветуй что-нибудь», «что посмотреть вечером»), THE SYSTEM SHALL ask exactly one concise clarifying question instead of guessing randomly.
- **REQ-09 (Specific Query Non-Clarify):** WHEN the user provides concrete criteria (genre, language, runtime, year, theme, or comparison), THE SYSTEM SHALL either select 1–3 matching films (`status="ok"`) or return `status="no_match"` without unnecessary clarification.

---

## 3. Диалоговый Telegram-бот (`DialogSession` и `bot.py`)

- **REQ-10 (Clarification Follow-Up):** WHILE the dialog session is awaiting clarification (`pending_query` is set), WHEN the user replies with preferences, THE SYSTEM SHALL combine the original request with the user's answer, clear `pending_query`, and perform movie selection.
- **REQ-11 (Show More Without Repeats):** WHEN the user sends «Ещё» (or «еще», «другие», «покажи ещё») after a previous recommendation, THE SYSTEM SHALL re-run the last active query excluding all previously shown `shown_ids` and all `excluded_ids`, returning only unseen films.
- **REQ-12 (No More Films Left):** IF no unseen matching films remain when the user sends «Ещё», THEN THE SYSTEM SHALL inform the user honestly without repeating previously shown films.
- **REQ-13 (Persistent Exclusions):** WHEN the user mentions a movie they already watched or do not want (e.g., «уже смотрел Начало», «смотрел Томирис», «не предлагай Матрицу»), THE SYSTEM SHALL resolve matching catalog `film_id`s and add them to `excluded_ids`.
- **REQ-14 (Exclusion Lifetime):** WHILE the dialog session is active (until `/start` or `/reset`), THE SYSTEM SHALL exclude all movies in `excluded_ids` from every subsequent recommendation and every «Ещё» request.
- **REQ-15 (Session Reset):** WHEN the user sends `/start` or `/reset`, THE SYSTEM SHALL clear `shown_ids`, `excluded_ids`, `pending_query`, and `last_query`, and reply with a short greeting and usage hint.
- **REQ-16 (Zero-Cost Local Model):** THE SYSTEM SHALL run the Telegram bot by default on local `qwen3.5:4b` via Ollama (`$0` API cost).

---

## 4. Надёжность и процесс разработки

- **REQ-17 (5-Run Reliability):** WHEN `check.py` is executed with `--runs 5` over the 30-query `Rare` dataset, THE SYSTEM SHALL report both the single-run average pass rate and the strict 5/5 reliability rate (share of queries that passed in all five runs).
- **REQ-18 (Automated Offline CI):** WHEN code is pushed or a pull request is opened, THE SYSTEM SHALL run `pytest` with stubbed clients (no API calls, no network LLM calls) via GitHub Actions and enforce local checks via `pre-commit`.
- **REQ-19 (TDD Commit Order):** THE SYSTEM SHALL record `SPEC.md` and tests in git history no later than the production code they specify.
