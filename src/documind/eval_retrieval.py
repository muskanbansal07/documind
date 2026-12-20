import json
import statistics
import sys
from datetime import date
from pathlib import Path

from google import genai

from documind.config import load_config
from documind.db import get_connection
from documind.ingest import CHUNK_SIZE, CHUNK_OVERLAP
from documind.metrics import recall_at_k, reciprocal_rank, precision_at_k
from documind.retrieve import hybrid_retrieve, MIN_SCORE

GOLDEN_PATH = Path("evals/golden.jsonl")
RESULTS_PATH = Path("evals/results/retrieval_baseline.json")


def load_golden(path: Path) -> list[dict]:
    """Load golden-set rows from a JSONL file, skipping blank lines."""
    result = []
    text = path.read_text(encoding="utf-8")
    
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            result.append(json.loads(stripped))
    return result


def evaluate_question(row: dict, retrieved: list[tuple[str, int]]) -> dict:
    """Compute retrieval metrics for one golden question by comparing (document, page) pairs; unanswerable questions get no recall or RR."""
    expected = [(row["doc"], page) for page in row["expected_pages"]]

    result = {
        "id": row["id"], 
        "category": row["category"], 
        "answerable": row["answerable"],
        "retrieved": retrieved,
        "gate_refused": not retrieved
    }

    if row["answerable"]:
        result["recall@1"] = recall_at_k(retrieved_pages=retrieved, expected_pages=expected, k=1)
        result["recall@3"] = recall_at_k(retrieved_pages=retrieved, expected_pages=expected, k=3)
        result["recall@5"] = recall_at_k(retrieved_pages=retrieved, expected_pages=expected, k=5)
        result["rr"] = reciprocal_rank(retrieved_pages=retrieved, expected_pages=expected)
        result["precision@5"] = precision_at_k(retrieved=retrieved, expected=expected, k=5)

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
    precision_5 = statistics.mean(r["precision@5"] for r in answerable)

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
        "precision@5": precision_5,
        "gate_stop_rate": gate_stop_rate,
        "false_gate_refusals": false_gate_refusals,
    }


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_PATH

    api_key, _ = load_config()
    client = genai.Client(api_key=api_key)

    rows = load_golden(GOLDEN_PATH)
    results = []

    with get_connection() as conn:
        for row in rows:
            chunks = hybrid_retrieve(conn, client, row["question"])

            retrieved = [(chunk.filename, chunk.page_number) for chunk in chunks]

            results.append(evaluate_question(row, retrieved))

    summary = summarize(results)

    print(json.dumps(summary, indent=2))

    for r in results:
        print(f"{r['id']}  {r['category']:<22} pages={r['retrieved']}  recall@5={r.get('recall@5', '-')}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "settings": {
            "min_score": MIN_SCORE, 
            "k": 5, 
            "candidates": 20, 
            "chunk_size": CHUNK_SIZE, 
            "overlap": CHUNK_OVERLAP,
            "date": str(date.today())
        },
        "summary": summary,
        "results": results,
    }

    out_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
