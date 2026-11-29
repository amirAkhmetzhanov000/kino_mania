import argparse
import json
import sys
from collections import Counter
from pathlib import Path

DEFAULT_LOG_PATH = Path("calls.jsonl")

# Цена за 1 млн токенов (input_usd, output_usd). Локальные модели через Ollama стоят $0.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "qwen3.5:4b": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-6-luna": (0.10, 0.40),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000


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

    outcomes = Counter(rec.get("outcome", "unknown") for rec in records)
    models = Counter(rec.get("model", "unknown") for rec in records)
    total_prompt = 0
    total_completion = 0
    total_tokens = 0
    total_cost = 0.0
    rejected_count = 0

    for rec in records:
        usage = rec.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        t_tok = int(usage.get("total_tokens", p_tok + c_tok))
        total_prompt += p_tok
        total_completion += c_tok
        total_tokens += t_tok
        total_cost += estimate_cost(rec.get("model", ""), p_tok, c_tok)
        rejected_count += len(rec.get("rejected") or [])

    n = len(records)
    print(f"Всего вызовов: {n}")
    print("Модели:")
    for model_name, cnt in models.most_common():
        print(f"  - {model_name}: {cnt}")
    print("Исходы:")
    for outcome, cnt in outcomes.most_common():
        print(f"  - {outcome}: {cnt}")
    print(f"Отклонённых чужих id: {rejected_count}")
    print(
        f"Токены: prompt={total_prompt}, completion={total_completion}, "
        f"total={total_tokens} (среднее на вызов: {total_tokens / n:.1f})"
    )
    print(f"Оценка стоимости: ${total_cost:.6f}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Сводка по журналу calls.jsonl")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    args = parser.parse_args()
    show_summary(args.log)


if __name__ == "__main__":
    main()
