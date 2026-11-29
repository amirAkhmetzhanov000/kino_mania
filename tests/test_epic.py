import json
from pathlib import Path

from kino import candidates, pick_big
from models import FilmPick, Recommendation
from tests.test_kino import FakeClient, FakeUsage, _read_calls, _resp

EPIC_SAMPLE_FILMS = [
    {
        "id": f"e-{i:03d}",
        "title": f"Фильм {i}",
        "year": 2000 + (i % 24),
        "minutes": 95 + (i % 60),
        "genres": ["драма"] if i % 2 == 0 else ["боевик"],
        "countries": ["США"],
        "languages": ["английский"],
        "description": f"Обычная история номер {i} о жизни в большом городе.",
    }
    for i in range(1, 51)
] + [
    {
        "id": "e-kz-1",
        "title": "Томирис",
        "year": 2019,
        "minutes": 155,
        "genres": ["драма", "история"],
        "countries": ["Казахстан"],
        "languages": ["казахский", "русский"],
        "description": "История сакской царицы Томирис, объединившей степные племена против Кира Великого.",
    },
    {
        "id": "e-kz-2",
        "title": "Бизнес по-казахски в Корее",
        "year": 2019,
        "minutes": 90,
        "genres": ["комедия"],
        "countries": ["Казахстан"],
        "languages": ["казахский", "русский"],
        "description": "Жомарт с родными едет в Корею налаживать отельный бизнес и попадает в комичные передряги.",
    },
    {
        "id": "e-fr-1",
        "title": "1+1",
        "year": 2011,
        "minutes": 112,
        "genres": ["комедия", "драма", "биография"],
        "countries": ["Франция"],
        "languages": ["французский"],
        "description": "Богатый аристократ в инвалидном кресле дружится с дерзким помощником из пригорода.",
    },
    {
        "id": "e-scifi-1",
        "title": "Начало",
        "year": 2010,
        "minutes": 148,
        "genres": ["фантастика", "триллер", "детектив"],
        "countries": ["США", "Великобритания"],
        "languages": ["английский", "французский"],
        "description": "Команда проникает в чужие сны, чтобы внедрить идею в подсознание наследника корпорации.",
    },
]


def test_candidates_returns_at_most_k_unique_ids_without_llm():
    ids = candidates("драма про город", EPIC_SAMPLE_FILMS, k=10)
    assert isinstance(ids, list)
    assert 1 <= len(ids) <= 10
    assert len(ids) == len(set(ids))
    valid_ids = {f["id"] for f in EPIC_SAMPLE_FILMS}
    assert all(fid in valid_ids for fid in ids)


def test_candidates_finds_relevant_film_by_description_and_filters():
    ids_tomiris = candidates("исторический фильм про царицу саков из Казахстана", EPIC_SAMPLE_FILMS, k=5)
    assert "e-kz-1" in ids_tomiris

    ids_kz_comedy = candidates("қазақша комедия", EPIC_SAMPLE_FILMS, k=5)
    assert "e-kz-2" in ids_kz_comedy

    ids_fr = candidates("французская комедия на французском языке до двух часов", EPIC_SAMPLE_FILMS, k=5)
    assert "e-fr-1" in ids_fr


def test_candidates_respects_impossible_hard_filters():
    ids_future = candidates("мультфильм 2031 года", EPIC_SAMPLE_FILMS, k=30)
    assert ids_future == []

    ids_spanish = candidates("фильм на испанском языке", EPIC_SAMPLE_FILMS, k=30)
    assert ids_spanish == []


def test_pick_big_sends_only_candidates_and_prints_from_catalog(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(
        [
            _resp(
                Recommendation(
                    status="ok",
                    reason="Подходит по сюжету про сны.",
                    picks=[FilmPick(film_id="e-scifi-1", why="Фантастика о снах.")],
                ),
                usage=FakeUsage(prompt_tokens=600, completion_tokens=40),
            )
        ]
    )

    outcome, ids = pick_big(client, "stub-model", "фантастика про сны", EPIC_SAMPLE_FILMS)

    assert outcome == "ok"
    assert ids == ["e-scifi-1"]
    assert len(client.calls) == 1

    # Verify the model received at most 30 candidates, NOT all 54 films
    user_content = client.calls[0]["messages"][1]["content"]
    catalog_str = user_content.split("<каталог>")[1].split("</каталог>")[0]
    sent_films = json.loads(catalog_str)
    assert 1 <= len(sent_films) <= 30

    out = capsys.readouterr().out
    assert "Начало" in out
    assert "2010" in out
    assert "148" in out

    logs = _read_calls(tmp_path)
    assert len(logs) == 1
    assert logs[0]["outcome"] == "ok"
    assert len(logs[0]["request"]["movie_ids"]) <= 30


def test_pick_big_rejects_foreign_id_and_logs_rejected(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(
        [
            _resp(
                Recommendation(
                    status="ok",
                    reason="Выдуманный фильм.",
                    picks=[FilmPick(film_id="e-9999", why="Несуществующий id.")],
                )
            )
        ]
    )

    outcome, ids = pick_big(client, "stub-model", "драма", EPIC_SAMPLE_FILMS)

    assert outcome == "invalid"
    assert ids == []
    assert "e-9999" not in capsys.readouterr().out
    logs = _read_calls(tmp_path)
    assert logs[-1]["outcome"] == "invalid"
    assert logs[-1]["rejected"] == ["e-9999"]


def test_pick_big_skips_llm_when_no_candidates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient([])

    outcome, ids = pick_big(client, "stub-model", "мультфильм 2031 года", EPIC_SAMPLE_FILMS)

    assert outcome == "no_match"
    assert ids == []
    assert len(client.calls) == 0
    assert _read_calls(tmp_path)[-1]["outcome"] == "no_match"
