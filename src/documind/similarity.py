"""Vector similarity helpers for semantic search."""

import numpy as np


def cosine_similarity(a, b) -> float:
    """Return the cosine similarity of two 1-D vectors, between -1 and 1.
    """

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError(f"vectors must have same shape, got {a.shape} and {b.shape}")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("zero vector has no direction, so can't compute cosine similarity")

    return float((a @ b)/(norm_a * norm_b))


def normalize_rows(matrix) -> np.ndarray:
    """Returns a new array where every row is scaled to length 1."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"2-D matrix was expected, got {matrix.shape}")

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("zero vector has no direction")

    return matrix / norms


def top_k(query, matrix, k: int) -> list[tuple[int, float]]:
    """Return the k best (row_index, score) pairs, best first."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")

    query = np.asarray(query, dtype=float)
    matrix = np.asarray(matrix, dtype=float)

    if query.shape[0] != matrix.shape[1]:
        raise ValueError(f"expected shape {matrix.shape[1]}, got shape {query.shape}")

    norm_query = np.linalg.norm(query)

    if norm_query == 0:
        raise ValueError("can't find similarity of zero vector")

    unit_query = query / norm_query

    scores = matrix @ unit_query

    best = np.argsort(scores)[::-1][:k]

    return [(int(i), float(scores[i])) for i in best]

