from documind.answer import Answer, REFUSAL
from documind.eval_answers import evaluate_answer


def test_evaluate_answer_flags_wrong_refusal():
    row = {"id": "q01", "category": "direct", "answerable": True}
    result = Answer(answer=REFUSAL, sources=[], refused=True)

    scored = evaluate_answer(row, result, None)

    assert scored["refusal_correct"] is False
    assert scored["faithfulness"] is None


