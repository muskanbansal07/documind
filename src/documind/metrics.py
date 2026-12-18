
def recall_at_k(retrieved_pages: list[int], expected_pages: list[int], k: int) -> float:
    """Returns the fraction of expected pages that appear in the top k retrieved."""
    if k < 1:
        raise ValueError(f"k should be >= 1, got {k}.")

    if not expected_pages:
        raise ValueError("expected_pages must not be empty, and unanswerable questions must be skipped.")

    retrieved = set(retrieved_pages[:k])
    expected = set(expected_pages)

    return len(expected & retrieved) / len(expected)
