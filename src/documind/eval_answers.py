import json
import statistics
import time
from pathlib import Path

from google import genai
from google.genai import errors

from documind.answer import Answer, answer
from documind.config import load_config
from documind.db import get_connection
from documind.eval_retrieval import GOLDEN_PATH, load_golden
from documind.judge import JudgeVerdict, faithfulness, judge
from documind.retrieve import hybrid_retrieve

SUBSET_IDS = {"q01", "q06", "q07", "q14", "q16", "q19", "q22", "q25"}
RESULTS_PATH = Path("evals/results/answers_baseline.json")
PLANTED_QUESTION = "What is the late fee for books?"
PLANTED_ANSWER = "The late fee is 5 rupees per book per day."
MAX_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 30
PAUSE_BETWEEN_QUESTIONS = 10


def evaluate_answer(row: dict, result: Answer, verdict: JudgeVerdict | None) -> dict:
    """Score one answer: was the refuse/answer decision right, and how faithful was it."""
    unsupported = []
    if verdict is not None:
        unsupported = [claim.claim for claim in verdict.claims if not claim.supported]

    return {
        "id": row["id"],
        "category": row["category"],
        "expected_answerable": row["answerable"],
        "refused": result.refused,
        "refusal_correct": result.refused == (not row["answerable"]),
        "answer": result.answer,
        "faithfulness": faithfulness(verdict) if verdict is not None else None,
        "unsupported": unsupported,
    }


def with_retries(call, label: str):
    """Run call(); on a Gemini server error (e.g. 503 overload) wait and try again."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call()
        except errors.ServerError as e:
            if attempt == MAX_ATTEMPTS:
                raise
            print(f"{label}: Gemini {e.code}, retry {attempt}/{MAX_ATTEMPTS - 1} in {RETRY_WAIT_SECONDS}s")
            time.sleep(RETRY_WAIT_SECONDS)


def score_question(conn, client, model: str, row: dict) -> dict:
    """Answer one golden question with the real pipeline, judge it if answered, and score it."""
    chunks = hybrid_retrieve(conn, client, row["question"])
    result = answer(conn, client, model, row["question"])

    verdict = None
    if not result.refused:
        cited_pages = {source.page for source in result.sources}
        cited_chunks = [c for c in chunks if c.page_number in cited_pages]
        verdict = judge(client, model, row["question"], result.answer, cited_chunks)

    return evaluate_answer(row, result, verdict)


def main() -> None:
    api_key, model = load_config()
    client = genai.Client(api_key=api_key)
    rows = [row for row in load_golden(GOLDEN_PATH) if row["id"] in SUBSET_IDS]

    with get_connection() as conn:
        # 1. Check the judge first: it must flag a planted lie that cites a real page-1 chunk.
        page_one = [c for c in hybrid_retrieve(conn, client, PLANTED_QUESTION) if c.page_number == 1]
        planted = with_retries(
            lambda: judge(client, model, PLANTED_QUESTION, PLANTED_ANSWER, page_one),
            "planted",
        )
        unsupported = [c.claim for c in planted.claims if not c.supported]
        print(f"planted lie: faithfulness={faithfulness(planted):.2f}, unsupported={unsupported}")

        # 2. Answer + judge each question in the subset.
        scored = []
        for row in rows:
            scored.append(with_retries(lambda: score_question(conn, client, model, row), row["id"]))
            time.sleep(PAUSE_BETWEEN_QUESTIONS)

    answered = [s for s in scored if s["faithfulness"] is not None]
    summary = {
        "n_questions": len(scored),
        "refusal_accuracy": statistics.mean(s["refusal_correct"] for s in scored),
        "n_answered": len(answered),
        "mean_faithfulness": statistics.mean(s["faithfulness"] for s in answered),
        "fully_faithful": sum(s["faithfulness"] == 1.0 for s in answered),
    }

    for s in scored:
        print(
            f"{s['id']}  refused={s['refused']}  correct={s['refusal_correct']}  "
            f"faith={s['faithfulness']}  unsupported={s['unsupported']}"
        )
    print(json.dumps(summary, indent=2))

    RESULTS_PATH.write_text(json.dumps({"model": model, "summary": summary, "results": scored}, indent=2))


if __name__ == "__main__":
    main()
