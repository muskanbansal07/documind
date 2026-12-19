import pytest

from documind.judge import faithfulness, JudgedClaim, JudgeVerdict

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