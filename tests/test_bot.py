from dialog import DialogSession
from models import FilmPick, Filters, Recommendation
from tests.test_kino import SAMPLE_FILMS, FakeClient, _resp


def test_clarify_then_followup_combines_context(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(
        [
            # Turn 1: vague query -> clarify
            _resp(Filters()),
            _resp(
                Recommendation(
                    status="clarify",
                    reason="Не указаны предпочтения.",
                    picks=[],
                    question="Хотите комедию, драму или фантастику?",
                )
            ),
            # Turn 2: user clarifies -> ok
            _resp(Filters(must_genres=["комедия"])),
            _resp(
                Recommendation(
                    status="ok",
                    reason="Подобрал французскую комедию.",
                    picks=[FilmPick(film_id="f-003", why="Тёплая французская комедия.")],
                )
            ),
        ]
    )
    session = DialogSession(films=SAMPLE_FILMS)

    reply1 = session.handle_message(client, "stub-model", "посоветуй что-нибудь на вечер")
    assert reply1.outcome == "clarify"
    assert reply1.ids == []
    assert "комедию, драму или фантастику" in reply1.text
    assert session.pending_query is not None

    reply2 = session.handle_message(client, "stub-model", "комедию")
    assert reply2.outcome == "ok"
    assert reply2.ids == ["f-003"]
    assert "1+1" in reply2.text
    assert session.pending_query is None
    assert "f-003" in session.shown_ids


def test_show_more_returns_unseen_films_without_repeats(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(
        [
            # Turn 1: initial query -> f-001
            _resp(Filters()),
            _resp(
                Recommendation(
                    status="ok",
                    reason="Первый подбор.",
                    picks=[FilmPick(film_id="f-001", why="Историческая драма.")],
                )
            ),
            # Turn 2: "Ещё" -> f-004 (f-001 must NOT be in catalog passed to model!)
            _resp(Filters()),
            _resp(
                Recommendation(
                    status="ok",
                    reason="Второй подбор.",
                    picks=[FilmPick(film_id="f-004", why="Казахстанский триллер.")],
                )
            ),
            # Turn 3: "еще" -> no_match
            _resp(Filters()),
            _resp(Recommendation(status="no_match", reason="Больше нет.", picks=[])),
        ]
    )
    session = DialogSession(films=SAMPLE_FILMS)

    r1 = session.handle_message(client, "stub-model", "казахстанский фильм")
    assert r1.outcome == "ok"
    assert r1.ids == ["f-001"]

    r2 = session.handle_message(client, "stub-model", "Ещё")
    assert r2.outcome == "ok"
    assert r2.ids == ["f-004"]
    assert "f-001" not in r2.ids
    # Verify f-001 was removed from catalog sent on turn 2 choice call
    turn2_choice_prompt = client.calls[3]["messages"][1]["content"]
    assert '"f-001"' not in turn2_choice_prompt

    r3 = session.handle_message(client, "stub-model", "еще")
    assert r3.outcome == "no_match"
    assert r3.ids == []


def test_exclusion_persists_until_end_of_conversation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(
        [
            # Turn 2: regular query after "уже смотрел Начало"
            _resp(Filters()),
            _resp(
                Recommendation(
                    status="ok",
                    reason="Подобрал другой фильм.",
                    picks=[FilmPick(film_id="f-004", why="Динамичный триллер.")],
                )
            ),
            # Turn 3: "Ещё" — f-002 ("Начало") must STILL be excluded
            _resp(Filters()),
            _resp(
                Recommendation(
                    status="ok",
                    reason="Ещё вариант.",
                    picks=[FilmPick(film_id="f-001", why="Эпическая драма.")],
                )
            ),
        ]
    )
    session = DialogSession(films=SAMPLE_FILMS)

    # Pure exclusion message (no LLM call required)
    r_excl = session.handle_message(client, "stub-model", "уже смотрел Начало")
    assert "f-002" in session.excluded_ids
    assert len(client.calls) == 0
    assert "Начало" in r_excl.text

    # Next query must not include f-002 in catalog
    r_next = session.handle_message(client, "stub-model", "посоветуй триллер")
    assert r_next.outcome == "ok"
    assert "f-002" not in r_next.ids
    choice_prompt_1 = client.calls[1]["messages"][1]["content"]
    assert '"f-002"' not in choice_prompt_1

    # "Ещё" must STILL exclude f-002 (and f-004)
    r_more = session.handle_message(client, "stub-model", "Ещё")
    assert r_more.outcome == "ok"
    assert "f-002" not in r_more.ids
    choice_prompt_2 = client.calls[3]["messages"][1]["content"]
    assert '"f-002"' not in choice_prompt_2
    assert '"f-004"' not in choice_prompt_2


def test_exclusion_combined_with_query_filters_immediately(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(
        [
            _resp(Filters()),
            _resp(
                Recommendation(
                    status="ok",
                    reason="Подобрал без Начала.",
                    picks=[FilmPick(film_id="f-004", why="Напряжённый триллер.")],
                )
            ),
        ]
    )
    session = DialogSession(films=SAMPLE_FILMS)

    reply = session.handle_message(client, "stub-model", "посоветуй триллер, уже смотрел Начало")
    assert "f-002" in session.excluded_ids
    assert reply.outcome == "ok"
    assert reply.ids == ["f-004"]
    assert '"f-002"' not in client.calls[1]["messages"][1]["content"]


def test_reset_clears_all_session_state():
    session = DialogSession(films=SAMPLE_FILMS)
    session.shown_ids.add("f-001")
    session.excluded_ids.add("f-002")
    session.pending_query = "что-нибудь"
    session.last_query = "триллер"

    session.reset()

    assert session.shown_ids == set()
    assert session.excluded_ids == set()
    assert session.pending_query is None
    assert session.last_query is None


def test_clarify_never_loops_more_than_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = FakeClient(
        [
            _resp(Filters()),
            _resp(
                Recommendation(
                    status="clarify",
                    reason="Слишком общий запрос.",
                    picks=[],
                    question="Какой **жанр** вам интересен?",
                )
            ),
            _resp(Filters()),
            _resp(
                Recommendation(
                    status="ok",
                    reason="Подобрал фантастику.",
                    picks=[FilmPick(film_id="f-002", why="Культовая фантастика.")],
                )
            ),
        ]
    )
    session = DialogSession(films=SAMPLE_FILMS)

    r1 = session.handle_message(client, "stub-model", "посоветуй что-нибудь")
    assert r1.outcome == "clarify"
    assert "**" not in r1.text  # Markdown asterisks stripped for plain Telegram text

    r2 = session.handle_message(client, "stub-model", "киберпанк")
    assert r2.outcome == "ok"
    assert r2.ids == ["f-002"]
    # Verify schema sent on follow-up choice call forbids 'clarify'
    followup_schema = client.calls[3]["response_format"]
    status_schema = followup_schema.model_json_schema()["properties"]["status"]
    assert "clarify" not in status_schema.get("enum", [])

