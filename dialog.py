from dataclasses import dataclass
import io
import re
from contextlib import redirect_stdout
from typing import Any

from kino import pick

MORE_TRIGGERS = {
    "ещё",
    "еще",
    "другие",
    "другое",
    "покажи ещё",
    "покажи еще",
    "ещё фильмы",
    "еще фильмы",
    "давай ещё",
    "давай еще",
    "тағы",
    "басқа",
}

EXCLUSION_PATTERNS = [
    r"(?:я\s+)?уже\s+смотрел[аи]?",
    r"(?:я\s+)?смотрел[аи]?",
    r"(?:я\s+)?уже\s+видел[аи]?",
    r"(?:я\s+)?видел[аи]?",
    r"не\s+предлагай",
    r"не\s+советуй",
    r"не\s+хочу",
    r"исключи",
    r"убери",
    r"көрдім",
]


@dataclass
class DialogReply:
    outcome: str
    ids: list[Any]
    text: str


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def _title_matches_in_text(title: str, normalized_text: str) -> bool:
    norm_title = _normalize_text(title)
    if not norm_title:
        return False
    if norm_title in normalized_text:
        return True
    # Match Russian inflection stem for single/multi-word titles >= 4 chars (e.g. "Начало" / "Начала", "Матрица" / "Матрицу")
    words = [w for w in re.findall(r"[а-яa-z0-9+]+", norm_title) if len(w) >= 3]
    if not words:
        return False
    if len(words) == 1 and len(words[0]) >= 5:
        stem = words[0][:-1]
        return re.search(rf"\b{re.escape(stem)}[а-яa-z]*\b", normalized_text) is not None
    return False


def extract_exclusions(
    text: str,
    films: list[dict[str, Any]],
) -> tuple[list[Any], list[str], str]:
    """Detect exclusion phrases ('уже смотрел ...'), return (matched_ids, matched_titles, remaining_query)."""
    norm = _normalize_text(text)
    has_exclusion_cue = any(re.search(pat, norm) for pat in EXCLUSION_PATTERNS)
    if not has_exclusion_cue:
        return [], [], text.strip()

    matched_ids: list[Any] = []
    matched_titles: list[str] = []
    cleaned = text

    for film in films:
        if _title_matches_in_text(film["title"], norm):
            matched_ids.append(film["id"])
            matched_titles.append(film["title"])

    # Remove exclusion clauses to see if the user also asked a new search query
    parts = re.split(r"[,.;!\n]+", text)
    kept_parts: list[str] = []
    for part in parts:
        part_norm = _normalize_text(part)
        if not part_norm:
            continue
        if any(re.search(pat, part_norm) for pat in EXCLUSION_PATTERNS):
            continue
        kept_parts.append(part.strip())

    remaining = ", ".join(kept_parts).strip()
    return matched_ids, matched_titles, remaining


class DialogSession:
    """Stateful movie recommendation conversation per chat/user."""

    def __init__(self, films: list[dict[str, Any]]):
        self.films = films
        self.films_by_id = {film["id"]: film for film in films}
        self.shown_ids: set[Any] = set()
        self.excluded_ids: set[Any] = set()
        self.pending_query: str | None = None
        self.last_query: str | None = None

    def reset(self) -> None:
        self.shown_ids.clear()
        self.excluded_ids.clear()
        self.pending_query = None
        self.last_query = None

    def _available_films(self, exclude_shown: bool = False) -> list[dict[str, Any]]:
        blocked = set(self.excluded_ids)
        if exclude_shown:
            blocked |= self.shown_ids
        return [film for film in self.films if film["id"] not in blocked]

    def _run_pick(
        self,
        client: Any,
        model: str,
        query: str,
        candidate_films: list[dict[str, Any]],
        *,
        allow_clarify: bool = True,
    ) -> tuple[str, list[Any], str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            outcome, ids = pick(client, model, query, candidate_films, allow_clarify=allow_clarify)
        clean_out = buf.getvalue().replace("**", "").strip()
        return outcome, ids, clean_out

    def handle_message(self, client: Any, model: str, text: str) -> DialogReply:
        raw = text.strip()
        if not raw:
            return DialogReply(
                outcome="clarify",
                ids=[],
                text="Напишите, какой фильм вы ищете (например: «триллер на казахском до двух часов»).",
            )

        norm = _normalize_text(raw).strip("!?., ")

        # 1. Handle "Ещё" (show more unseen films for last_query)
        if norm in MORE_TRIGGERS:
            if not self.last_query:
                return DialogReply(
                    outcome="clarify",
                    ids=[],
                    text="Сначала напишите, какой фильм подобрать — потом можно просить «Ещё»!",
                )
            remaining_films = self._available_films(exclude_shown=True)
            if not remaining_films:
                return DialogReply(
                    outcome="no_match",
                    ids=[],
                    text="Новых фильмов в каталоге больше не осталось. Отправьте /reset, чтобы начать заново.",
                )
            outcome, ids, output = self._run_pick(
                client, model, self.last_query, remaining_films, allow_clarify=False
            )
            if outcome == "ok":
                self.shown_ids.update(ids)
                return DialogReply(outcome="ok", ids=ids, text=output)
            if outcome == "no_match":
                return DialogReply(
                    outcome="no_match",
                    ids=[],
                    text="Больше новых подходящих фильмов по этому запросу нет. Попробуйте другой запрос или /reset.",
                )
            return DialogReply(
                outcome=outcome,
                ids=[],
                text=output or f"Не удалось подобрать ещё фильмы ({outcome}). Попробуйте позже.",
            )

        # 2. Detect persistent exclusions ("уже смотрел Начало")
        excl_ids, excl_titles, remaining_query = extract_exclusions(raw, self.films)
        excl_prefix = ""
        if excl_ids:
            self.excluded_ids.update(excl_ids)
            titles_str = ", ".join(f"«{t}»" for t in excl_titles)
            excl_prefix = f"Запомнил, исключил до конца разговора: {titles_str}.\n"
            if not remaining_query:
                return DialogReply(
                    outcome="ok",
                    ids=[],
                    text=excl_prefix + "Напишите следующий запрос или «Ещё», чтобы подобрать другие фильмы.",
                )
            raw = remaining_query
        elif any(re.search(pat, norm) for pat in EXCLUSION_PATTERNS) and not remaining_query:
            return DialogReply(
                outcome="ok",
                ids=[],
                text="Понял, учту это! (Этого фильма не было в каталоге.) Напишите, что подобрать.",
            )

        # 3. Combine with pending clarification query if waiting for user answer
        was_clarifying = self.pending_query is not None
        if self.pending_query is not None:
            effective_query = f"{self.pending_query}. Уточнение: {raw}"
            self.pending_query = None
        else:
            effective_query = raw

        available_films = self._available_films(exclude_shown=False)
        if not available_films:
            return DialogReply(
                outcome="no_match",
                ids=[],
                text="Все фильмы каталога уже исключены. Отправьте /reset, чтобы сбросить диалог.",
            )

        # Enforce at most ONE clarifying question per query
        outcome, ids, output = self._run_pick(
            client,
            model,
            effective_query,
            available_films,
            allow_clarify=not was_clarifying,
        )

        if outcome == "clarify":
            self.pending_query = effective_query
            return DialogReply(outcome="clarify", ids=[], text=excl_prefix + output)

        if outcome == "ok":
            self.last_query = effective_query
            self.shown_ids.update(ids)
            return DialogReply(outcome="ok", ids=ids, text=excl_prefix + output)

        if outcome == "no_match":
            self.last_query = effective_query
            return DialogReply(
                outcome="no_match",
                ids=[],
                text=excl_prefix + (output or "В каталоге не нашлось подходящего фильма."),
            )

        return DialogReply(
            outcome=outcome,
            ids=[],
            text=excl_prefix + (output or f"Произошла ошибка ({outcome}). Попробуйте ещё раз."),
        )
