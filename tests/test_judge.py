import json
import pytest
from unittest.mock import Mock

from documind.judge import faithfulness, JudgedClaim, JudgeVerdict, build_judge_prompt, judge, JUDGE_RULES

PRINTING_CLAIMS = [
    JudgedClaim(
        claim="colour printing costs ten rupees", 
        supported=True, 
        chunk_id=1
    ),
    JudgedClaim(
        claim="printers are on the ground floor",
        supported=True,
        chunk_id=1
    ),
    JudgedClaim(
        claim="you can pay with UPI",
        supported=False,
        chunk_id=None),
]


def test_faithfulness_counts_supported_claims():
    result = faithfulness(JudgeVerdict(claims=PRINTING_CLAIMS))
    assert result == pytest.approx(2/3)


def test_faithfulness_empty_claim_raises():
    with pytest.raises(ValueError, match="no claims"):
        faithfulness(JudgeVerdict(claims=[]))


def test_build_judge_prompt_wraps_chunks_and_answer(make_chunk):
    chunk = make_chunk(1, 2, "Colour printing costs ten rupees per page.")

    prompt = build_judge_prompt("How much is colour printing?", "It costs ten rupees.", [chunk])

    assert '<chunk id="1">' in prompt
    assert "Colour printing costs ten rupees per page." in prompt
    assert "<answer>It costs ten rupees.</answer>" in prompt


def test_judge_flags_real_id_false_claim(make_chunk):
    chunk = make_chunk(1, 2, "Late returns are charged at ten rupees per book per day.")

    fake = Mock()
    fake.models.generate_content.return_value = Mock(text=json.dumps({
        "claims": [
        {"claim": "the late fee is 5 rupees", "supported": False, "chunk_id": None},
        ],
    }))

    verdict = judge(fake, "test-model", "What is the late fee?", "The late fee is 5 rupees per day.", [chunk])

    assert faithfulness(verdict) == 0.0
    assert fake.models.generate_content.call_args.kwargs["config"].system_instruction == JUDGE_RULES
    assert fake.models.generate_content.call_args.kwargs["config"].temperature == 0