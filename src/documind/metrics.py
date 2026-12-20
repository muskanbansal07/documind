
def recall_at_k(retrieved_pages: list[tuple[str, int]], expected_pages: list[tuple[str, int]], k: int) -> float:
    """Returns the fraction of expected pages that appear in the top k retrieved."""
    if k < 1:
        raise ValueError(f"k should be >= 1, got {k}.")

    if not expected_pages:
        raise ValueError("expected_pages must not be empty, and unanswerable questions must be skipped.")

    retrieved = set(retrieved_pages[:k])
    expected = set(expected_pages)

    return len(expected & retrieved) / len(expected)


def reciprocal_rank(retrieved_pages: list[tuple[str, int]], expected_pages: list[tuple[str, int]]) -> float:
    """Returns the inverse of the first position where an expected page appears in the retrieved pages."""

    if not expected_pages:
        raise ValueError("expected_pages must not be empty, and unanswerable questions must be skipped.")

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in expected_pages:
            return 1 / rank

    return 0.0


def precision_at_k(retrieved: list[tuple[str, int]], expected: list[tuple[str, int]], k: int) -> float:
    """Fraction of the top-k items that are relevant, counting repeats."""
    if k < 1:
        raise ValueError(f"k should be >= 1, got {k}.")
    
    if not expected:
        raise ValueError("expected must not be empty, and unanswerable questions must be skipped.")

    top_k = retrieved[:k]
    if not top_k:
        return 0.0

    return len([item for item in top_k if item in expected]) / len(top_k)
