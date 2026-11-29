import json
from pathlib import Path

try:
    import httpx2 as httpx
except ImportError:
    import httpx

import openai
import pydantic

from kino import pick
from models import FilmPick, Recommendation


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
        "title": "Паразиты",
        "year": 2019,
        "minutes": 132,
        "genres": ["триллер", "комедия"],
        "countries": ["Южная Корея"],
        "languages": ["корейский"],
        "description": "Бедная семья устраивается работать в особняк богачей.",
    },
]


class FakeUsage:
    def __init__(self, prompt_tokens: int = 100, completion_tokens: int = 20):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens


class FakeMessage:
    def __init__(self, refusal: str | None = None, parsed: Recommendation | None = None):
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
    def __init__(self, fake_response: FakeResponse | None = None, error: Exception | None = None):
        self.fake_response = fake_response
        self.error = error
        self.chat = self
        self.completions = self

    def parse(self, **kwargs) -> FakeResponse:
        if self.error is not None:
            raise self.error
        assert self.fake_response is not None
        return self.fake_response


def _make_client(
    parsed: Recommendation | None = None,
    *,
    refusal: str | None = None,
    finish_reason: str = "stop",
    usage: FakeUsage | None = None,
) -> FakeClient:
    message = FakeMessage(refusal=refusal, parsed=parsed)
    choice = FakeChoice(finish_reason=finish_reason, message=message)
    return FakeClient(fake_response=FakeResponse(choices=[choice], usage=usage))


def _read_calls(tmp_path: Path) -> list[dict]:
    log_path = tmp_path / "calls.jsonl"
    assert log_path.exists()
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_valid_pick_prints_catalog_fields_and_logs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_client(
        Recommendation(
            status="ok",
            reason="Подходит историческая драма из Казахстана.",
            picks=[FilmPick(film_id="f-001", why="Казахстанский исторический фильм.")],
        ),
        usage=FakeUsage(prompt_tokens=150, completion_tokens=30),
    )

    outcome, ids = pick(client, "stub-model", "историческое кино из Казахстана", SAMPLE_FILMS)

    assert outcome == "ok"
    assert ids == ["f-001"]

    out = capsys.readouterr().out
    assert "Томирис" in out
    assert "2019" in out
    assert "155" in out
    assert "История сакской царицы Томирис." in out
    assert "Казахстанский исторический фильм." in out

    logs = _read_calls(tmp_path)
    assert len(logs) == 1
    assert logs[0]["model"] == "stub-model"
    assert logs[0]["outcome"] == "ok"
    assert logs[0]["request"]["query"] == "историческое кино из Казахстана"
    assert logs[0]["usage"]["total_tokens"] == 180


def test_foreign_id_returns_invalid_and_logs_rejected(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_client(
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

    out = capsys.readouterr().out
    assert "Томирис" not in out
    assert "f-999" not in out

    logs = _read_calls(tmp_path)
    assert logs[0]["outcome"] == "invalid"
    assert logs[0]["rejected"] == ["f-999"]


def test_duplicate_ids_deduplicated(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_client(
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
    assert len(ids) == len(set(ids))
    assert capsys.readouterr().out.count("Начало") == 1


def test_more_than_three_picks_truncated(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_client(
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
    assert "Паразиты" not in capsys.readouterr().out


def test_no_match_returns_empty_ids_and_logs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = _make_client(
        Recommendation(status="no_match", reason="Нет подходящих фильмов.", picks=[])
    )

    outcome, ids = pick(client, "stub-model", "мультфильм 2031 года", SAMPLE_FILMS)

    assert outcome == "no_match"
    assert ids == []
    assert "Томирис" not in capsys.readouterr().out
    assert _read_calls(tmp_path)[0]["outcome"] == "no_match"


def test_refusal_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = _make_client(parsed=None, refusal="I cannot comply.")

    outcome, ids = pick(client, "stub-model", "провокация", SAMPLE_FILMS)

    assert outcome == "refusal"
    assert ids == []
    assert _read_calls(tmp_path)[0]["outcome"] == "refusal"


def test_length_finish_reason_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = _make_client(parsed=None, finish_reason="length")

    outcome, ids = pick(client, "stub-model", "длинный запрос", SAMPLE_FILMS)

    assert outcome == "length"
    assert ids == []
    assert _read_calls(tmp_path)[0]["outcome"] == "length"


def test_connection_error_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    client = FakeClient(error=openai.APIConnectionError(request=req))

    outcome, ids = pick(client, "stub-model", "запрос", SAMPLE_FILMS)

    assert outcome == "no_connection"
    assert ids == []
    assert _read_calls(tmp_path)[0]["outcome"] == "no_connection"


def test_api_status_error_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    client = FakeClient(error=openai.APIStatusError("rate limit", response=resp, body=None))

    outcome, ids = pick(client, "stub-model", "запрос", SAMPLE_FILMS)

    assert outcome == "error_429"
    assert ids == []
    assert _read_calls(tmp_path)[0]["outcome"] == "error_429"


def test_validation_error_handled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        Recommendation.model_validate({"status": "broken"})
    except pydantic.ValidationError as exc:
        val_err = exc

    client = FakeClient(error=val_err)
    outcome, ids = pick(client, "stub-model", "запрос", SAMPLE_FILMS)

    assert outcome == "invalid"
    assert ids == []
    assert _read_calls(tmp_path)[0]["outcome"] == "invalid"
