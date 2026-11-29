import argparse
import io
import json
import sys
import time
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from kino import LOG_FILE, create_client, load_films, pick
from show import estimate_cost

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


def run_model_benchmark(
    model_name: str | None,
    queries: list[dict[str, Any]],
    films: list[dict[str, Any]],
    runs: int = 1,
    quiet: bool = False,
) -> dict[str, Any]:
    client, model = create_client(model_override=model_name)

    outcomes: Counter[str] = Counter()
    foreign_ids_caught = 0
    condition_violations = 0
    expected_total = 0
    expected_passed = 0
    total_cost = 0.0
    total_tokens = 0
    run_scores: list[tuple[int, int]] = []
    per_query_passes: dict[int, int] = {i: 0 for i, q in enumerate(queries) if q.get("expect") is not None}

    t_start = time.perf_counter()

    for run_idx in range(1, runs + 1):
        run_passed = 0
        run_expected = 0
        print(f"=== Модель: {model} | Прогон {run_idx}/{runs} ({len(queries)} запросов) ===")

        for idx, item in enumerate(queries, start=1):
            query = item["query"]
            expect = item.get("expect")
            offset_before = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0

            if quiet:
                with redirect_stdout(io.StringIO()):
                    outcome, ids = pick(client, model, query, films)
            else:
                print(f"[{idx}/{len(queries)}] Запрос: {query}")
                outcome, ids = pick(client, model, query, films)

            outcomes[outcome] += 1
            new_records = _read_new_records(LOG_FILE, offset_before)
            for rec in new_records:
                foreign_ids_caught += len(rec.get("rejected") or [])
                condition_violations += len(rec.get("filter_violations") or [])
                usage = rec.get("usage") or {}
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                total_tokens += p_tok + c_tok
                total_cost += estimate_cost(model, p_tok, c_tok)

            passed = None
            if expect is not None:
                expected_total += 1
                run_expected += 1
                passed = evaluate_expectation(outcome, ids, expect)
                if passed:
                    expected_passed += 1
                    run_passed += 1
                    per_query_passes[idx - 1] += 1
                forbid = expect.get("forbid") or []
                if forbid and any(fid in ids for fid in forbid):
                    condition_violations += 1

            tag = ""
            if passed is True:
                tag = " [PASS]"
            elif passed is False:
                tag = f" [FAIL, expect={expect}]"
            print(f"  [{idx:02d}/{len(queries)}] {query} -> {outcome}, {ids}{tag}")

        run_scores.append((run_passed, run_expected))
        pct = (run_passed / run_expected * 100) if run_expected else 0.0
        print(f"Итог прогона {run_idx}: пройдено {run_passed}/{run_expected} ({pct:.1f}%)\n")

    elapsed = time.perf_counter() - t_start
    pass_rate = (expected_passed / expected_total * 100) if expected_total else 0.0
    n_expected_queries = len(per_query_passes)
    all_runs_passed = sum(1 for c in per_query_passes.values() if c == runs)
    all_runs_rate = (all_runs_passed / n_expected_queries * 100) if n_expected_queries else 0.0

    print("=" * 55)
    print(f"Итоги check.py ({model}, прогонов: {runs}):")
    print(f"  ok: {outcomes.get('ok', 0)}")
    print(f"  no_match: {outcomes.get('no_match', 0)}")
    print(f"  invalid: {outcomes.get('invalid', 0)}")
    for k, v in sorted(outcomes.items()):
        if k not in {"ok", "no_match", "invalid"}:
            print(f"  {k}: {v}")
    print(f"  Чужих id поймано проверкой: {foreign_ids_caught}")
    print(f"  Нарушений условий: {condition_violations}")
    print(
        f"  Средняя доля пройденных в одном прогоне: {expected_passed}/{expected_total} "
        f"({pass_rate:.1f}%)"
    )
    if runs > 1:
        print(
            f"  Прошли во всех {runs} прогонах ({runs}/{runs}): "
            f"{all_runs_passed}/{n_expected_queries} ({all_runs_rate:.1f}%)"
        )
    print(f"  Время: {elapsed:.1f} с | Токены: {total_tokens} | Цена: ${total_cost:.6f}\n")

    return {
        "model": model,
        "runs": runs,
        "run_scores": run_scores,
        "expected_passed": expected_passed,
        "expected_total": expected_total,
        "pass_rate": pass_rate,
        "all_runs_passed": all_runs_passed,
        "n_expected_queries": n_expected_queries,
        "all_runs_rate": all_runs_rate,
        "foreign_ids": foreign_ids_caught,
        "condition_violations": condition_violations,
        "elapsed_sec": elapsed,
        "total_tokens": total_tokens,
        "cost_usd": total_cost,
        "outcomes": dict(outcomes),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Прогон набора запросов queries.json")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--runs", type=int, default=1, help="Число прогонов на модель")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Список моделей для бенчмарка (например: --models qwen3.5:4b qwen2.5:7b)",
    )
    parser.add_argument("--clear-log", action="store_true", help="Очистить calls.jsonl перед прогоном")
    parser.add_argument("--quiet", action="store_true", help="Не печатать описания фильмов при прогоне")
    args = parser.parse_args()

    if args.clear_log and LOG_FILE.exists():
        LOG_FILE.unlink()

    films = load_films(args.catalog)
    with args.queries.open("r", encoding="utf-8") as fh:
        queries: list[dict[str, Any]] = json.load(fh)

    models_to_run = args.models if args.models else [None]
    results = []
    for model_name in models_to_run:
        res = run_model_benchmark(
            model_name=model_name,
            queries=queries,
            films=films,
            runs=args.runs,
            quiet=args.quiet,
        )
        results.append(res)

    if len(results) >= 2:
        print("### Сравнение моделей (таблица для README)")
        print(
            "| Модель | Прогоны | Доля пройденных | По прогонам | Чужие id до проверки | Нарушения условий | Время (с) | Цена ($) |"
        )
        print("|---|---:|---:|---|---:|---:|---:|---:|")
        for r in results:
            per_run = ", ".join(f"{p}/{t}" for p, t in r["run_scores"])
            print(
                f"| {r['model']} | {r['runs']} | {r['pass_rate']:.1f}% ({r['expected_passed']}/{r['expected_total']}) "
                f"| {per_run} | {r['foreign_ids']} | {r['condition_violations']} "
                f"| {r['elapsed_sec']:.1f} | ${r['cost_usd']:.4f} |"
            )


if __name__ == "__main__":
    main()
