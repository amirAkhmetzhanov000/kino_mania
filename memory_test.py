import sys
from pathlib import Path

from pydantic import BaseModel

from kino import create_client, load_films


class FilmFacts(BaseModel):
    year: int
    minutes: int


SAMPLE_IDS = [
    "f-001",  # Дастур
    "f-003",  # Томирис
    "f-004",  # Бизнес по-казахски в Корее
    "f-007",  # Лифт
    "f-010",  # Келинка Сабина
    "f-011",  # Престиж
    "f-016",  # 1+1
    "f-024",  # Интерстеллар
    "f-032",  # Побег из Шоушенка
    "f-039",  # Паразиты
]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    films = load_films(Path("films.json"))
    by_id = {f["id"]: f for f in films}
    client, model = create_client()

    year_errors = 0
    min_errors = 0
    film_errors = 0

    print(f"Опыт с памятью модели (без каталога), модель: {model}\n")
    print("| Фильм | Год (каталог) | Год (модель) | Мин (каталог) | Мин (модель) | Совпадение |")
    print("|---|---:|---:|---:|---:|---|")

    for film_id in SAMPLE_IDS:
        film = by_id[film_id]
        prompt = (
            f"Назови год выхода и длительность в минутах фильма «{film['title']}». "
            "Ответь только числами в формате JSON с полями year и minutes."
        )
        kwargs = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": FilmFacts,
        }
        if "qwen" in model.lower():
            kwargs["reasoning_effort"] = "none"

        resp = client.chat.completions.parse(**kwargs)
        parsed = resp.choices[0].message.parsed

        y_ok = parsed is not None and parsed.year == film["year"]
        m_ok = parsed is not None and parsed.minutes == film["minutes"]
        if not y_ok:
            year_errors += 1
        if not m_ok:
            min_errors += 1
        if not (y_ok and m_ok):
            film_errors += 1

        pred_y = parsed.year if parsed else "ошибка"
        pred_m = parsed.minutes if parsed else "ошибка"
        status = "Да" if (y_ok and m_ok) else "Нет"
        print(
            f"| {film['title']} | {film['year']} | {pred_y} | "
            f"{film['minutes']} | {pred_m} | {status} |"
        )

    print(
        f"\nИтог: расхождений по фильмам — {film_errors} из {len(SAMPLE_IDS)} "
        f"(ошибки по году: {year_errors}, ошибки по длительности: {min_errors})."
    )


if __name__ == "__main__":
    main()
