import json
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
