import pytest

from documind.eval_retrieval import load_golden, evaluate_question


def test_load_golden_skips_blank_lines(tmp_path):
    file_path = tmp_path / "golden.jsonl"
    file_path.write_text('{"id": "q01"}\n    \n{"id": "q02"}\n')
    rows = load_golden(file_path)
    assert len(rows) == 2
    assert rows[0]["id"] == "q01"


def test_evaluate_question_answerable_question_gets_metrics():
    row = {"id": "q01", "category": "direct", "answerable": True, "expected_pages": [1]}
    result = evaluate_question(row, [2, 1, 4])
    assert result["recall@1"] == 0.0
    assert result["recall@3"] == 1.0
    assert result["rr"] == 0.5
    assert result["gate_refused"] is False


def test_evaluate_question_unanswerable_question_does_not_gets_metrics():
    row = {"id": "q02", "category": "off_topic", "answerable": False, "expected_pages": []}
    result = evaluate_question(row, [])
    assert "recall@5" not in result
    assert result["gate_refused"] is True