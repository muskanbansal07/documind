from pydantic import BaseModel


class JudgedClaim(BaseModel):
    """One fact from the answer, and whether the cited chunks support it."""
    claim: str
    supported: bool
    chunk_id: int | None


class JudgeVerdict(BaseModel):
    """The judge's claim-by-claim check of one answer."""
    claims: list[JudgedClaim]


def faithfulness(verdict: JudgeVerdict) -> float:
    """Return the fraction of claims supported by the chunks; raise if there are none."""
    if not verdict.claims:
        raise ValueError("verdict has no claims to match.")
    return sum(claim.supported for claim in verdict.claims) / len(verdict.claims)