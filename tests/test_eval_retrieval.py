import pytest

from documind.eval_retrieval import load_golden, evaluate_question, summarize


def test_load_golden_skips_blank_lines(tmp_path):
    file_path = tmp_path / "golden.jsonl"
    file_path.write_text('{"id": "q01"}\n    \n{"id": "q02"}\n')
    rows = load_golden(file_path)
    assert len(rows) == 2
    assert rows[0]["id"] == "q01"


def test_evaluate_question_answerable_question_gets_metrics():
    row = {"id": "q01", "category": "direct", "answerable": True, "doc": "library_guide.pdf", "expected_pages": [1]}
    result = evaluate_question(row, [("library_guide.pdf", 2), ("library_guide.pdf", 1), ("library_guide.pdf", 4)])
    assert result["recall@1"] == 0.0
    assert result["recall@3"] == 1.0
    assert result["rr"] == 0.5
    assert result["gate_refused"] is False
    assert result["precision@5"] == pytest.approx(1/3)


def test_evaluate_question_unanswerable_question_does_not_gets_metrics():
    row = {"id": "q02", "category": "off_topic", "answerable": False, "expected_pages": []}
    result = evaluate_question(row, [])
    assert "recall@5" not in result
    assert result["gate_refused"] is True


def test_summarize_averages_answerable_only():
    rows = [
        {"answerable": True, "recall@1": 1.0, "recall@3": 1.0, "recall@5": 1.0, "rr": 1.0, "precision@5": 1.0, "gate_refused": False},
        {"answerable": True, "recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "rr": 0.0, "precision@5": 0.0, "gate_refused": True},
        {"answerable": False, "category": "off_topic", "gate_refused": True}
        ]

    result = summarize(rows)
    assert result["mrr"] == pytest.approx(0.5)
    assert result["false_gate_refusals"] == 1
    assert result["gate_stop_rate"]["off_topic"] == 1.0
    assert result["precision@5"] == pytest.approx(0.5)


def test_evaluate_question_wrong_document_same_page_is_a_miss():
    row = {"id": "q06", "category": "distractor", "answerable": True, "doc": "library_guide.pdf", "expected_pages": [1]}
    retrieved = [("hostel_handbook.pdf", 1), ("library_guide.pdf", 1)]
    result = evaluate_question(row, retrieved)
    assert result["recall@1"] == 0.0
    assert result["rr"] == 0.5
    assert result["precision@5"] == 0.5
