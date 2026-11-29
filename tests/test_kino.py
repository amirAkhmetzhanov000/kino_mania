import json
from pathlib import Path
from typing import Any

try:
    import httpx2 as httpx
except ImportError:
    import httpx

import openai
import pydantic

from kino import apply_filters, matches_filters, pick
from models import FilmPick, Filters, Recommendation


SAMPLE_FILMS = [
    {
        "id": "f-001",
        "title": "Томирис",
        "year": 2019,
        "minutes": 155,
        "genres": ["драма", "история"],
        "countries": ["Казахстан"],
        "languages": ["казахский", "русский"],
        "description": "История сакской царицы Томирис.",
    },
    {
        "id": "f-002",
        "title": "Начало",
        "year": 2010,
        "minutes": 148,
        "genres": ["фантастика", "триллер"],
        "countries": ["США", "Великобритания"],
        "languages": ["английский"],
        "description": "Команда проникает в чужие сны.",
    },
    {
        "id": "f-003",
        "title": "1+1",
        "year": 2011,
        "minutes": 112,
        "genres": ["комедия", "драма"],
        "countries": ["Франция"],
        "languages": ["французский"],
        "description": "История дружбы аристократа и его помощника.",
    },
    {
        "id": "f-004",
        "title": "Штурм",
        "year": 2022,
        "minutes": 90,
        "genres": ["триллер", "драма"],
        "countries": ["Казахстан", "Россия"],
        "languages": ["русский", "казахский"],
        "description": "Учителя и жители спасают детей при захвате сельской школы.",
    },
]


class FakeUsage:
    def __init__(self, prompt_tokens: int = 100, completion_tokens: int = 20):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens


class FakeMessage:
    def __init__(self, refusal: str | None = None, parsed: Any = None):
        self.refusal = refusal
        self.parsed = parsed


class FakeChoice:
    def __init__(self, finish_reason: str, message: FakeMessage):
        self.finish_reason = finish_reason
        self.message = message


class FakeResponse:
    def __init__(self, choices: list[FakeChoice], usage: FakeUsage | None = None):
        self.choices = choices
        self.usage = usage


class FakeClient:
    def __init__(self, responses: list[FakeResponse | Exception]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = self
        self.completions = self

    def parse(self, **kwargs) -> FakeResponse:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _resp(
    parsed: Any = None,
    *,
    refusal: str | None = None,
    finish_reason: str = "stop",
    usage: FakeUsage | None = None,
) -> FakeResponse:
    return FakeResponse(
        choices=[FakeChoice(finish_reason=finish_reason, message=FakeMessage(refusal=refusal, parsed=parsed))],
        usage=usage,
    )


def _make_two_step_client(
    recommendation: Recommendation,
    filters: Filters | None = None,
    usage: FakeUsage | None = None,
) -> FakeClient:
    return FakeClient(
        [
            _resp(filters or Filters(), usage=usage),
            _resp(recommendation, usage=usage),
        ]
    )


def _read_calls(tmp_path: Path) -> list[dict]:
    log_path = tmp_path / "calls.jsonl"
    assert log_path.exists()
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- Common contract tests ---


def test_valid_pick_prints_catalog_fields_and_logs_both_steps(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_two_step_client(
        Recommendation(
            status="ok",
            reason="Подходит историческая драма из Казахстана.",
            picks=[FilmPick(film_id="f-001", why="Казахстанский исторический фильм.")],
        ),
        filters=Filters(languages=["казахский"]),
        usage=FakeUsage(prompt_tokens=150, completion_tokens=30),
    )

    outcome, ids = pick(client, "stub-model", "историческое кино на казахском", SAMPLE_FILMS)

    assert outcome == "ok"
    assert ids == ["f-001"]

    out = capsys.readouterr().out
    assert "Томирис" in out
    assert "2019" in out
    assert "155" in out
    assert "История сакской царицы Томирис." in out

    logs = _read_calls(tmp_path)
    assert len(logs) == 2
    assert logs[0]["step"] == "filters"
    assert logs[1]["step"] == "choice"
    assert logs[1]["model"] == "stub-model"
    assert logs[1]["outcome"] == "ok"
    assert logs[1]["usage"]["total_tokens"] == 180


def test_foreign_id_returns_invalid_and_logs_rejected(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_two_step_client(
        Recommendation(
            status="ok",
            reason="Подобрал фильмы.",
            picks=[
                FilmPick(film_id="f-001", why="Из каталога."),
                FilmPick(film_id="f-999", why="Выдуманный фильм."),
            ],
        ),
        usage=FakeUsage(),
    )

    outcome, ids = pick(client, "stub-model", "любой фильм", SAMPLE_FILMS)

    assert outcome == "invalid"
    assert ids == []
    assert "Томирис" not in capsys.readouterr().out

    logs = _read_calls(tmp_path)
    assert logs[-1]["step"] == "choice"
    assert logs[-1]["outcome"] == "invalid"
    assert logs[-1]["rejected"] == ["f-999"]


def test_duplicate_ids_deduplicated(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_two_step_client(
        Recommendation(
            status="ok",
            reason="Два одинаковых фильма.",
            picks=[
                FilmPick(film_id="f-002", why="Причина 1."),
                FilmPick(film_id="f-002", why="Причина 2."),
            ],
        )
    )

    outcome, ids = pick(client, "stub-model", "фантастика", SAMPLE_FILMS)

    assert outcome == "ok"
    assert ids == ["f-002"]
    assert capsys.readouterr().out.count("Начало") == 1


def test_more_than_three_picks_truncated(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_two_step_client(
        Recommendation(
            status="ok",
            reason="Четыре фильма.",
            picks=[
                FilmPick(film_id="f-001", why="1"),
                FilmPick(film_id="f-002", why="2"),
                FilmPick(film_id="f-003", why="3"),
                FilmPick(film_id="f-004", why="4"),
            ],
        )
    )

    outcome, ids = pick(client, "stub-model", "любой фильм", SAMPLE_FILMS)

    assert outcome == "ok"
    assert ids == ["f-001", "f-002", "f-003"]
    assert "Штурм" not in capsys.readouterr().out


def test_no_match_returns_empty_ids_and_logs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_two_step_client(
        Recommendation(status="no_match", reason="Нет подходящих фильмов.", picks=[])
    )

    outcome, ids = pick(client, "stub-model", "мультфильм 2031 года", SAMPLE_FILMS)

    assert outcome == "no_match"
    assert ids == []
    assert "Томирис" not in capsys.readouterr().out
    assert _read_calls(tmp_path)[-1]["outcome"] == "no_match"


def test_common_single_call_stub_compatibility(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(
        [
            _resp(
                Recommendation(
                    status="ok",
                    reason="Прямой ответ заглушки Common.",
                    picks=[FilmPick(film_id="f-003", why="Подходит.")],
                )
            )
        ]
    )

    outcome, ids = pick(client, "stub-model", "комедия", SAMPLE_FILMS)
    assert outcome == "ok"
    assert ids == ["f-003"]


def test_refusal_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient([_resp(parsed=None, refusal="I cannot comply.")])

    outcome, ids = pick(client, "stub-model", "провокация", SAMPLE_FILMS)
    assert outcome == "refusal"
    assert ids == []
    assert _read_calls(tmp_path)[-1]["outcome"] == "refusal"


def test_length_finish_reason_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient([_resp(parsed=None, finish_reason="length")])

    outcome, ids = pick(client, "stub-model", "длинный запрос", SAMPLE_FILMS)
    assert outcome == "length"
    assert ids == []
    assert _read_calls(tmp_path)[-1]["outcome"] == "length"


def test_connection_error_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    client = FakeClient([openai.APIConnectionError(request=req)])

    outcome, ids = pick(client, "stub-model", "запрос", SAMPLE_FILMS)
    assert outcome == "no_connection"
    assert ids == []
    assert _read_calls(tmp_path)[-1]["outcome"] == "no_connection"


def test_api_status_error_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    client = FakeClient([openai.APIStatusError("rate limit", response=resp, body=None)])

    outcome, ids = pick(client, "stub-model", "запрос", SAMPLE_FILMS)
    assert outcome == "error_429"
    assert ids == []
    assert _read_calls(tmp_path)[-1]["outcome"] == "error_429"


def test_validation_error_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        Recommendation.model_validate({"status": "broken"})
    except pydantic.ValidationError as exc:
        val_err = exc

    client = FakeClient([val_err])
    outcome, ids = pick(client, "stub-model", "запрос", SAMPLE_FILMS)
    assert outcome == "invalid"
    assert ids == []
    assert _read_calls(tmp_path)[-1]["outcome"] == "invalid"


# --- Rare filter tests ---


def test_filters_default_all_none():
    f = Filters()
    assert f.max_minutes is None
    assert f.year_from is None
    assert f.year_to is None
    assert f.languages is None
    assert f.exclude_genres is None
    assert f.must_genres is None
    assert len(apply_filters(SAMPLE_FILMS, f)) == len(SAMPLE_FILMS)


def test_apply_filters_all_fields():
    filtered = apply_filters(
        SAMPLE_FILMS,
        Filters(
            max_minutes=120,
            year_from=2020,
            year_to=2023,
            languages=["казахский"],
            must_genres=["триллер"],
            exclude_genres=["комедия"],
        ),
    )
    assert [f["id"] for f in filtered] == ["f-004"]
    assert matches_filters(SAMPLE_FILMS[3], Filters(max_minutes=90))
    assert not matches_filters(SAMPLE_FILMS[0], Filters(max_minutes=120))


def test_empty_after_filters_short_circuits_without_second_call(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient([_resp(Filters(languages=["испанский"]))])

    outcome, ids = pick(client, "stub-model", "фильм на испанском", SAMPLE_FILMS)

    assert outcome == "no_match"
    assert ids == []
    assert len(client.calls) == 1  # second call skipped!
    logs = _read_calls(tmp_path)
    assert len(logs) == 2
    assert logs[0]["step"] == "filters"
    assert logs[0]["outcome"] == "ok"
    assert logs[1]["step"] == "choice"
    assert logs[1]["outcome"] == "no_match"
    assert logs[1]["request"]["movie_ids"] == []


def test_post_choice_filter_recheck_catches_violation(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # Filter restricts to <= 120 min (only f-003 and f-004 pass),
    # but stub returns f-001 (155 min) from the full catalog -> must be caught by code!
    client = _make_two_step_client(
        Recommendation(
            status="ok",
            reason="Выбрал Томирис.",
            picks=[FilmPick(film_id="f-001", why="Казахский фильм.")],
        ),
        filters=Filters(max_minutes=120, languages=["казахский"]),
    )

    outcome, ids = pick(client, "stub-model", "на казахском до двух часов", SAMPLE_FILMS)

    assert outcome == "invalid"
    assert ids == []
    assert "Томирис" not in capsys.readouterr().out
    logs = _read_calls(tmp_path)
    assert logs[-1]["step"] == "choice"
    assert logs[-1]["outcome"] == "invalid"
    assert logs[-1]["filter_violations"] == ["f-001"]


# --- Legendary clarify contract tests ---


def test_clarify_returns_empty_ids_prints_question_and_logs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_two_step_client(
        Recommendation(
            status="clarify",
            reason="Запрос слишком общий.",
            picks=[],
            question="Какой жанр или настроение вам сейчас ближе?",
        )
    )

    outcome, ids = pick(client, "stub-model", "посоветуй что-нибудь", SAMPLE_FILMS)

    assert outcome == "clarify"
    assert ids == []
    out = capsys.readouterr().out
    assert "Какой жанр или настроение вам сейчас ближе?" in out
    assert "Томирис" not in out

    logs = _read_calls(tmp_path)
    assert logs[-1]["step"] == "choice"
    assert logs[-1]["outcome"] == "clarify"


def test_choice_schema_accepts_clarify_even_with_active_filters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = _make_two_step_client(
        Recommendation(
            status="ok",
            reason="Подходит.",
            picks=[FilmPick(film_id="f-003", why="Короткая комедия.")],
        ),
        filters=Filters(max_minutes=120),
    )

    outcome, ids = pick(client, "stub-model", "комедия до двух часов", SAMPLE_FILMS)
    assert outcome == "ok"
    assert ids == ["f-003"]
    choice_schema = client.calls[1]["response_format"]
    validated = choice_schema.model_validate({"status": "clarify", "reason": "?", "picks": []})
    assert validated.status == "clarify"


