"""Tests for similarity.py."""
import math

import numpy as np

import pytest

from documind.similarity import cosine_similarity, normalize_rows, top_k


def test_identical_vectors_score_one():
    score = cosine_similarity([1, 2, 3], [1, 2, 3])
    assert score == pytest.approx(1.0)


def test_orthogonal_vectors_score_zero():
    score = cosine_similarity([1, 0], [0, 1])
    assert score == pytest.approx(0.0)


def test_opposite_vectors_score_minus_one():
    score = cosine_similarity([1, 2], [-1, -2])
    assert score == pytest.approx(-1.0)


def test_same_direction_different_length_scores_one():
    score = cosine_similarity([1, 2], [2, 4])
    assert score == pytest.approx(1.0)


def test_matches_hand_worked_value():
    score = cosine_similarity([2, 0, 1], [1, 3, 4])
    expected = 6 / (math.sqrt(5) * math.sqrt(26))
    assert score == pytest.approx(expected)


@pytest.mark.parametrize(
        "a, b",
        [
            ([0, 0], [1, 2]),
            ([1, 2], [0, 0]),
            ([0, 0], [0, 0]),
        ],
        ids=["first_vector_zero", "second_vector_zero", "both_vectors_zero"]
)
def test_zero_vector_raises(a, b):
    with pytest.raises(ValueError):
        cosine_similarity(a, b)


def test_different_shapes_raise():
    with pytest.raises(ValueError, match="shape"):
        cosine_similarity([1, 2], [1, 2, 4])


def test_normalize_rows_gives_unit_length_rows():
    result = normalize_rows([[3, 4], [1, 0]])
    assert np.linalg.norm(result, axis=1) == pytest.approx([1, 1])


def test_normalize_rows_keeps_direction():
    result = normalize_rows([[3, 4]])
    assert result[0] == pytest.approx([0.6, 0.8])


def test_normalize_rows_zero_row_raises():
    with pytest.raises(ValueError, match="zero"):
        normalize_rows([[3, 4], [0, 0]])


def test_normalize_rows_does_not_change_input():
    original = np.array([[3.0, 4.0]])
    before = original.copy()
    normalize_rows(original)
    assert np.array_equal(original, before)


INDEX = [[1.0, 0.0],   # row 0
         [0.0, 1.0],   # row 1
         [0.6, 0.8]]   # row 2


def test_top_k_returns_best_rows_in_order():
    result = top_k([1, 0], INDEX, k=2)
    assert result == [(0, pytest.approx(1.0)), (2, pytest.approx(0.6))]


def test_top_k_normalizes_the_query():
    result = top_k([5, 0], INDEX, k=2)
    assert result == [(0, pytest.approx(1.0)), (2, pytest.approx(0.6))]


def test_top_k_zero_query_raises():
    with pytest.raises(ValueError, match="zero"):
        top_k([0, 0], INDEX, k=2)


def test_top_k_with_k_bigger_than_rows_returns_all():
    result = top_k([1, 0], INDEX, k=10)
    assert result == [(0, pytest.approx(1.0)), (2, pytest.approx(0.6)), (1, pytest.approx(0.0))]


def test_top_k_k_zero_raises():
    with pytest.raises(ValueError, match="at least 1"):
        top_k([1, 0], INDEX, k=0)


def test_top_k_wrong_query_length_raises():
    with pytest.raises(ValueError, match="shape"):
        top_k([1, 0, 0], INDEX, k=2)



