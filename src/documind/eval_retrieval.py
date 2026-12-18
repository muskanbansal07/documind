import json
import statistics
from pathlib import Path

from documind.metrics import recall_at_k, reciprocal_rank


def load_golden(path: Path) -> list[dict]:
    """Load golden-set rows from a JSONL file, skipping blank lines."""
    result = []
    text = path.read_text(encoding="utf-8")
    
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            result.append(json.loads(stripped))
    return result


def evaluate_question(row: dict, retrieved_pages: list[int]) -> dict:
    """Compute retrieval metrics for one golden question; unanswerable questions get no recall or RR."""

    result = {
        "id": row["id"], 
        "category": row["category"], 
        "answerable": row["answerable"],
        "retrieved_pages": retrieved_pages,
        "gate_refused": not retrieved_pages
    }

    if row["answerable"]:
        result["recall@1"] = recall_at_k(retrieved_pages=retrieved_pages, expected_pages=row["expected_pages"], k=1)
        result["recall@3"] = recall_at_k(retrieved_pages=retrieved_pages, expected_pages=row["expected_pages"], k=3)
        result["recall@5"] = recall_at_k(retrieved_pages=retrieved_pages, expected_pages=row["expected_pages"], k=5)
        result["rr"] = reciprocal_rank(retrieved_pages=retrieved_pages, expected_pages=row["expected_pages"])

    return result


def summarize(results: list[dict]) -> dict:
    """Average recall and MRR over answerable questions, and count gate refusals per category."""
    answerable = []
    unanswerable = []

    for result in results:
        if result["answerable"]:
            answerable.append(result)
        else:
            unanswerable.append(result)

    recall_1 = statistics.mean(r["recall@1"] for r in answerable)
    recall_3 = statistics.mean(r["recall@3"] for r in answerable)
    recall_5 = statistics.mean(r["recall@5"] for r in answerable)
    mrr = statistics.mean(r["rr"] for r in answerable)

    gate_stop_rate = {}
    for category in ("off_topic", "on_topic_unanswerable"):
        in_category = [r for r in unanswerable if r["category"] == category]

        if not in_category:
            continue

        gate_stop_rate[category] = sum(r["gate_refused"] for r in in_category) / len(in_category)

    false_gate_refusals = sum(r["gate_refused"] for r in answerable)

    return {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "recall@1": recall_1,
        "recall@3": recall_3,
        "recall@5": recall_5,
        "mrr": mrr,
        "gate_stop_rate": gate_stop_rate,
        "false_gate_refusals": false_gate_refusals,
    }
