import argparse
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import tiktoken

from check import evaluate_expectation
from kino import (
    INSTRUCTIONS,
    LOG_FILE,
    _build_parse_kwargs,
    _call_model,
    _get_response_format,
    _validate_and_present_choice,
    candidates,
    create_client,
    load_films,
    log_call,
    pick_big,
)
from models import Filters
from show import estimate_cost

BIG_CATALOG_PATH = Path("films_big.json")
QUERIES_PATH = Path("queries.json")


def measure_catalog_tokens(films: list[dict[str, Any]]) -> dict[str, int]:
    payload = json.dumps(films, ensure_ascii=False, separators=(",", ":"))
    enc = tiktoken.get_encoding("o200k_base")
    return {
        "films": len(films),
        "chars": len(payload),
        "tokens_o200k_base": len(enc.encode(payload)),
    }


def measure_recall_at_k(
    queries: list[dict[str, Any]],
    films: list[dict[str, Any]],
    k: int = 30,
) -> dict[str, Any]:
    must_total = 0
    must_hits = 0
    misses: list[str] = []
    t0 = time.perf_counter()

    for item in queries:
        expect = item.get("expect") or {}
        must = expect.get("must")
        if not must:
            continue
        must_total += 1
        cand_ids = candidates(item["query"], films, k=k)
        if any(mid in cand_ids for mid in must):
            must_hits += 1
        else:
            misses.append(f"{item['query']} (must={must})")

    elapsed = time.perf_counter() - t0
    rate = (must_hits / must_total * 100) if must_total else 0.0
    return {
        "k": k,
        "hits": must_hits,
        "total": must_total,
        "recall_pct": rate,
        "elapsed_sec": elapsed,
        "misses": misses,
    }


def pick_full_catalog(
    client: Any,
    model: str,
    query: str,
    films: list[dict[str, Any]],
) -> tuple[str, list[Any]]:
    """Baseline for Epic comparison: send the ENTIRE 1000+ catalog in one prompt."""
    movies_by_id = {film["id"]: film for film in films}
    all_ids = [film["id"] for film in films]
    json_films = json.dumps(films, ensure_ascii=False, separators=(",", ":"))
    user_prompt = f"<каталог>{json_films}</каталог>\n<запрос>{query}</запрос>"
    parse_kwargs = _build_parse_kwargs(
        model=model,
        system_prompt=INSTRUCTIONS,
        user_prompt=user_prompt,
        response_format=_get_response_format(films, allow_clarify=False),
    )
    parsed, err, usage, elapsed = _call_model(client, parse_kwargs)
    if err is not None:
        return log_call(
            model=model,
            movie_ids=all_ids,
            query=query,
            outcome=(err, []),
            step="choice",
            usage=usage,
            latency_sec=elapsed,
        )
    return _validate_and_present_choice(
        parsed=parsed,
        filters=Filters(),
        movies_by_id=movies_by_id,
        model=model,
        query=query,
        sent_ids=all_ids,
        usage=usage,
        elapsed=elapsed,
    )


def _read_new_records(start_offset: int) -> list[dict[str, Any]]:
    if not LOG_FILE.exists():
        return []
    with LOG_FILE.open("r", encoding="utf-8") as fh:
        fh.seek(start_offset)
        return [json.loads(line) for line in fh if line.strip()]


def _call_with_429_retry(
    picker_fn,
    client: Any,
    model: str,
    query: str,
    films: list[dict[str, Any]],
    label: str,
) -> tuple[str, list[Any], list[dict[str, Any]]]:
    outcome, ids = "error_429", []
    new_recs: list[dict[str, Any]] = []
    for attempt in range(4):
        offset = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0
        with redirect_stdout(io.StringIO()):
            outcome, ids = picker_fn(client, model, query, films)
        new_recs = _read_new_records(offset)
        if outcome != "error_429":
            break
        if LOG_FILE.exists():
            with LOG_FILE.open("r+", encoding="utf-8") as fh:
                fh.truncate(offset)
        wait_s = 25 * (attempt + 1)
        print(f"    [429 rate limit on {label}, retrying in {wait_s}s...]", flush=True)
        time.sleep(wait_s)
    return outcome, ids, new_recs


def run_paired_comparison(
    client: Any,
    model: str,
    queries: list[dict[str, Any]],
    films: list[dict[str, Any]],
    delay_sec: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    stats = {
        "big": {"mode": "30 кандидатов (pick_big)", "passed": 0, "total": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "elapsed_sec": 0.0},
        "full": {"mode": "Весь каталог в промпте", "passed": 0, "total": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "elapsed_sec": 0.0},
    }

    print(f"\n=== Попарное сравнение Epic | модель={model} | запросов={len(queries)} ===", flush=True)
    for idx, item in enumerate(queries, start=1):
        query = item["query"]
        expect = item.get("expect")

        t1 = time.perf_counter()
        out_big, ids_big, recs_big = _call_with_429_retry(
            pick_big, client, model, query, films, f"pick_big #{idx}"
        )
        dt_big = time.perf_counter() - t1

        if out_big == "error_429":
            print(f"  [{idx:02d}/{len(queries)}] Достигнут лимит квоты API (429), завершаем сравнение на {idx - 1} запросах.", flush=True)
            break

        t2 = time.perf_counter()
        out_full, ids_full, recs_full = _call_with_429_retry(
            pick_full_catalog, client, model, query, films, f"full #{idx}"
        )
        dt_full = time.perf_counter() - t2

        if out_full == "error_429":
            print(f"  [{idx:02d}/{len(queries)}] Достигнут лимит квоты API (429) на полном каталоге, завершаем сравнение на {idx - 1} запросах.", flush=True)
            break

        for key, out, ids, recs, dt in (
            ("big", out_big, ids_big, recs_big, dt_big),
            ("full", out_full, ids_full, recs_full, dt_full),
        ):
            s = stats[key]
            s["elapsed_sec"] += dt
            for rec in recs:
                u = rec.get("usage") or {}
                p = int(u.get("prompt_tokens", 0))
                c = int(u.get("completion_tokens", 0))
                s["prompt_tokens"] += p
                s["completion_tokens"] += c
                s["cost_usd"] += estimate_cost(model, p, c)
            if expect is not None:
                s["total"] += 1
                if evaluate_expectation(out, ids, expect):
                    s["passed"] += 1

        ok_b = evaluate_expectation(out_big, ids_big, expect) if expect is not None else None
        ok_f = evaluate_expectation(out_full, ids_full, expect) if expect is not None else None
        print(
            f"  [{idx:02d}/{len(queries)}] {query}\n"
            f"     30 cand: {out_big} {ids_big} [{'PASS' if ok_b else 'FAIL'}] ({dt_big:.1f}s)\n"
            f"     full   : {out_full} {ids_full} [{'PASS' if ok_f else 'FAIL'}] ({dt_full:.1f}s)",
            flush=True,
        )
        if delay_sec > 0 and idx < len(queries):
            time.sleep(delay_sec)

    for s in stats.values():
        s["total_tokens"] = s["prompt_tokens"] + s["completion_tokens"]
        s["pass_rate"] = (s["passed"] / s["total"] * 100) if s["total"] else 0.0
    return stats["big"], stats["full"]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Замеры уровня Epic (recall@30 и сравнение с полным каталогом)")
    parser.add_argument("--catalog", type=Path, default=BIG_CATALOG_PATH)
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--model", default=None, help="Облачная модель (по умолчанию из .env MODEL)")
    parser.add_argument("--limit", type=int, default=0, help="Ограничить число запросов (0 = все)")
    parser.add_argument("--full-delay", type=float, default=0.0, help="Пауза (с) между полными запросами")
    parser.add_argument(
        "--recall-only",
        action="store_true",
        help="Посчитать только размер каталога в токенах и recall@30 (без вызовов LLM)",
    )
    args = parser.parse_args()

    films = load_films(args.catalog)
    queries = json.loads(args.queries.read_text(encoding="utf-8"))
    if args.limit > 0:
        queries = queries[: args.limit]

    tok_stats = measure_catalog_tokens(films)
    print(
        f"Каталог {args.catalog}: {tok_stats['films']} фильмов, "
        f"{tok_stats['chars']} символов, {tok_stats['tokens_o200k_base']} токенов (o200k_base)"
    )

    rec = measure_recall_at_k(queries, films, k=args.k)
    print(
        f"Отбор без модели (recall@{rec['k']}): {rec['hits']}/{rec['total']} "
        f"({rec['recall_pct']:.1f}%) за {rec['elapsed_sec']:.3f} с"
    )
    if rec["misses"]:
        print("Промахи отбора:")
        for m in rec["misses"]:
            print(f"  - {m}")

    if args.recall_only:
        return

    client, model = create_client(model_override=args.model)
    res_big, res_full = run_paired_comparison(
        client, model, queries, films, delay_sec=args.full_delay
    )

    print("\n### Сравнение Epic (таблица для README)")
    print("| Вариант | Доля пройденных | Входные токены | Всего токенов | Цена ($) | Время (с) |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in (res_big, res_full):
        print(
            f"| {r['mode']} | {r['pass_rate']:.1f}% ({r['passed']}/{r['total']}) "
            f"| {r['prompt_tokens']} | {r['total_tokens']} | ${r['cost_usd']:.4f} | {r['elapsed_sec']:.1f} |"
        )


if __name__ == "__main__":
    main()
