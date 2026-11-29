import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_LOG_PATH = Path("calls.jsonl")

# Цена за 1 млн токенов (input_usd, output_usd). Локальные модели через Ollama стоят $0.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "qwen3.5:4b": (0.0, 0.0),
    "qwen2.5:7b": (0.0, 0.0),
    "gemma3:4b": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-6-luna": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000


def _summarize_group(records: list[dict]) -> None:
    steps = Counter(rec.get("step") or "single" for rec in records)
    # Один пользовательский запрос = один вызов step="filters" (или "single" для старых записей Common)
    user_queries = steps.get("filters", 0) + steps.get("single", 0)

    # Итоговые исходы запросов: choice-записи + filters-записи, не перешедшие в choice (no_match/ошибки) + single
    query_outcomes: Counter[str] = Counter()
    call_outcomes: Counter[str] = Counter()
    total_prompt = 0
    total_completion = 0
    total_tokens = 0
    total_cost = 0.0
    total_latency = 0.0
    rejected_count = 0
    filter_violations_count = 0

    for rec in records:
        outcome = rec.get("outcome", "unknown")
        step = rec.get("step")
        call_outcomes[outcome] += 1
        if step == "choice" or step is None or (step == "filters" and outcome != "ok"):
            query_outcomes[outcome] += 1

        usage = rec.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        t_tok = int(usage.get("total_tokens", p_tok + c_tok))
        total_prompt += p_tok
        total_completion += c_tok
        total_tokens += t_tok
        total_cost += estimate_cost(rec.get("model", ""), p_tok, c_tok)
        total_latency += float(rec.get("latency_sec") or 0.0)
        rejected_count += len(rec.get("rejected") or [])
        filter_violations_count += len(rec.get("filter_violations") or [])

    n_calls = len(records)
    print(
        f"  Пользовательских запросов: {user_queries} "
        f"(вызовов LLM: {n_calls} — filters: {steps.get('filters', 0)}, choice: {steps.get('choice', 0)})"
    )
    print("  Исходы запросов:")
    for outcome, cnt in query_outcomes.most_common():
        print(f"    - {outcome}: {cnt}")
    print(f"  Отклонённых чужих id: {rejected_count} | Нарушений фильтров: {filter_violations_count}")
    avg_q = total_tokens / user_queries if user_queries else 0.0
    print(
        f"  Токены: prompt={total_prompt}, completion={total_completion}, "
        f"total={total_tokens} (среднее на запрос: {avg_q:.1f})"
    )
    if total_latency > 0:
        avg_lat = total_latency / user_queries if user_queries else 0.0
        print(f"  Время: всего {total_latency:.1f} с (среднее на запрос: {avg_lat:.2f} с)")
    print(f"  Оценка стоимости: ${total_cost:.6f}")


def show_summary(log_path: Path = DEFAULT_LOG_PATH) -> None:
    if not log_path.exists():
        print(f"Журнал {log_path} не найден.")
        return

    records = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        print("Журнал пуст.")
        return

    print("Общая сводка по calls.jsonl:")
    _summarize_group(records)

    by_model: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_model[rec.get("model", "unknown")].append(rec)

    if len(by_model) >= 2:
        print("\nПо моделям:")
        for model_name, recs in by_model.items():
            print(f"\n[{model_name}]")
            _summarize_group(recs)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Сводка по журналу calls.jsonl")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    args = parser.parse_args()
    show_summary(args.log)


if __name__ == "__main__":
    main()
