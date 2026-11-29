import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from kino import LOG_FILE, create_client, load_films, pick

DEFAULT_QUERIES_PATH = Path("queries.json")
DEFAULT_CATALOG_PATH = Path("films.json")


def evaluate_expectation(outcome: str, ids: list[Any], expect: dict[str, Any]) -> bool:
    if expect.get("no_match"):
        return outcome == "no_match" and len(ids) == 0

    if outcome != "ok":
        return False

    must = expect.get("must")
    if must and not any(film_id in ids for film_id in must):
        return False

    forbid = expect.get("forbid")
    if forbid and any(film_id in ids for film_id in forbid):
        return False

    return True


def _read_new_records(log_path: Path, start_offset: int) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    with log_path.open("r", encoding="utf-8") as fh:
        fh.seek(start_offset)
        return [json.loads(line) for line in fh if line.strip()]


def run_check(
    queries_path: Path = DEFAULT_QUERIES_PATH,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    clear_log: bool = False,
) -> None:
    if clear_log and LOG_FILE.exists():
        LOG_FILE.unlink()

    films = load_films(catalog_path)
    with queries_path.open("r", encoding="utf-8") as fh:
        queries: list[dict[str, Any]] = json.load(fh)

    client, model = create_client()

    outcomes: Counter[str] = Counter()
    foreign_ids_caught = 0
    expected_total = 0
    expected_passed = 0

    print(f"Запуск check.py: {len(queries)} запросов, модель={model}\n")

    for idx, item in enumerate(queries, start=1):
        query = item["query"]
        expect = item.get("expect")
        print(f"[{idx}/{len(queries)}] Запрос: {query}")

        offset_before = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0
        outcome, ids = pick(client, model, query, films)
        outcomes[outcome] += 1

        for rec in _read_new_records(LOG_FILE, offset_before):
            foreign_ids_caught += len(rec.get("rejected") or [])

        status_line = f"  -> outcome={outcome}, ids={ids}"
        if expect is not None:
            expected_total += 1
            if evaluate_expectation(outcome, ids, expect):
                expected_passed += 1
                status_line += " [PASS]"
            else:
                status_line += f" [FAIL, expect={expect}]"
        print(status_line)
        print()

    print("=" * 50)
    print("Итоги check.py:")
    print(f"  ok: {outcomes.get('ok', 0)}")
    print(f"  no_match: {outcomes.get('no_match', 0)}")
    print(f"  invalid: {outcomes.get('invalid', 0)}")
    for k, v in sorted(outcomes.items()):
        if k not in {"ok", "no_match", "invalid"}:
            print(f"  {k}: {v}")
    print(f"  Чужих id поймано проверкой: {foreign_ids_caught}")
    print(f"  Запросов с ожиданием пройдено: {expected_passed}/{expected_total}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Прогон набора запросов queries.json")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument(
        "--clear-log",
        action="store_true",
        help="Очистить calls.jsonl перед прогоном",
    )
    args = parser.parse_args()
    run_check(args.queries, args.catalog, clear_log=args.clear_log)


if __name__ == "__main__":
    main()
