"""Judge the same saved answer text with judge v2."""
import json
import time
import statistics
from pathlib import Path

from google import genai

from documind.config import load_config
from documind.db import get_connection
from documind.eval_answers import RESULTS_PATH, PLANTED_QUESTION, PLANTED_ANSWER, with_retries, PAUSE_BETWEEN_QUESTIONS
from documind.eval_retrieval import load_golden, GOLDEN_PATH
from documind.judge import judge, faithfulness, JudgeVerdict
from documind.retrieve import hybrid_retrieve

OUT_PATH = Path("evals/results/answers_judge_v2.json")
WRONG_MATH_QUESTION = "If I return a book three days late, how much will I be charged?"
WRONG_MATH_ANSWER = "Late returns are charged at ten rupees per book per day, so returning a book three days late costs forty rupees."


def judge_on_pages(conn, client, model, question, answer, pages, label) -> JudgeVerdict:
    """Judge one answer against the retrieved chunks from the given pages."""
    chunks = hybrid_retrieve(conn, client, question)
    kept_chunks = [chunk for chunk in chunks if chunk.page_number in pages]

    if not kept_chunks:
        raise ValueError(f"No chunks from pages {pages} for label {label}.")
    
    return with_retries(lambda: judge(client, model, question, answer, kept_chunks), label)


def print_verdict(label: str, verdict: JudgeVerdict) -> None:
    """Print one verdict: its label, faithfulness score, and unsupported claims."""
    unsupported = [c.claim for c in verdict.claims if not c.supported]
    print(f"{label}: faithfulness={faithfulness(verdict):.2f}  unsupported={unsupported}")


def main():
    api_key, model = load_config()
    client = genai.Client(api_key=api_key)
    with get_connection() as conn:
        planted = judge_on_pages(conn, client, model, PLANTED_QUESTION, PLANTED_ANSWER, {1}, "planted lie")

        print_verdict("planted lie", planted)

        wrong_math = judge_on_pages(conn, client, model, WRONG_MATH_QUESTION, WRONG_MATH_ANSWER, {1}, "wrong maths")

        print_verdict("wrong maths", wrong_math)

        text = RESULTS_PATH.read_text()
        saved = json.loads(text)["results"]

        rows = load_golden(GOLDEN_PATH)
        golden = {row["id"]: row for row in rows}

        rejudged = []
        for result in saved:
            if result["faithfulness"] is None:
                continue

            golden_row = golden[result["id"]]

            verdict = judge_on_pages(conn, client, model, golden_row["question"], result["answer"], set(golden_row["expected_pages"]), result["id"])

            print_verdict(result["id"], verdict)

            rejudged.append({
                "id": result["id"],
                "faithfulness_v1": result["faithfulness"],
                "faithfulness_v2": faithfulness(verdict),
                "unsupported_v2": [c.claim for c in verdict.claims if not c.supported]
            })

            time.sleep(PAUSE_BETWEEN_QUESTIONS)

    summary = {
        "n_rejudged": len(rejudged),
        "mean_faithfulness_v1": statistics.mean(r["faithfulness_v1"] for r in rejudged),
        "mean_faithfulness_v2": statistics.mean(r["faithfulness_v2"] for r in rejudged),
        "planted_lie": faithfulness(planted),
        "wrong_maths": faithfulness(wrong_math),
    }

    OUT_PATH.write_text(json.dumps({"summary": summary, "results": rejudged}, indent=2))
    
    print(json.dumps(summary, indent=2))
            



if __name__ == "__main__":
    main()