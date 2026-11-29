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


def run_mode(
    mode_label: str,
    picker_fn,
    client: Any,
    model: str,
    queries: list[dict[str, Any]],
    films: list[dict[str, Any]],
) -> dict[str, Any]:
    passed = 0
    total = 0
    prompt_tokens = 0
    completion_tokens = 0
    cost_usd = 0.0
    t0 = time.perf_counter()

    print(f"\n=== {mode_label} | модель={model} | запросов={len(queries)} ===")
    for idx, item in enumerate(queries, start=1):
        query = item["query"]
        expect = item.get("expect")
        offset = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0
        with redirect_stdout(io.StringIO()):
            outcome, ids = picker_fn(client, model, query, films)

        for rec in _read_new_records(offset):
            u = rec.get("usage") or {}
            p = int(u.get("prompt_tokens", 0))
            c = int(u.get("completion_tokens", 0))
            prompt_tokens += p
            completion_tokens += c
            cost_usd += estimate_cost(model, p, c)

        tag = ""
        if expect is not None:
            total += 1
            ok = evaluate_expectation(outcome, ids, expect)
            if ok:
                passed += 1
                tag = " [PASS]"
            else:
                tag = f" [FAIL, expect={expect}]"
        print(f"  [{idx:02d}/{len(queries)}] {query} -> {outcome}, {ids}{tag}")

    elapsed = time.perf_counter() - t0
    rate = (passed / total * 100) if total else 0.0
    return {
        "mode": mode_label,
        "passed": passed,
        "total": total,
        "pass_rate": rate,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost_usd": cost_usd,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Замеры уровня Epic (recall@30 и сравнение с полным каталогом)")
    parser.add_argument("--catalog", type=Path, default=BIG_CATALOG_PATH)
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--model", default=None, help="Облачная модель (по умолчанию из .env MODEL)")
    parser.add_argument("--limit", type=int, default=0, help="Ограничить число запросов (0 = все)")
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
    res_big = run_mode("30 кандидатов (pick_big)", pick_big, client, model, queries, films)
    res_full = run_mode("Весь каталог в промпте", pick_full_catalog, client, model, queries, films)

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
