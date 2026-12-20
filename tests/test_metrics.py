import pytest
from documind.metrics import recall_at_k, reciprocal_rank, precision_at_k

Q14_RETRIEVED = [("library_guide.pdf", 2), ("hostel_handbook.pdf", 2), ("library_guide.pdf", 2)]
Q14_EXPECTED = [("library_guide.pdf", 2)]


@pytest.mark.parametrize(
    "retrieved, expected, k, want",
    [
       ([2, 1, 4, 1, 2], [1], 3, 1.0),
       ([2, 1, 4, 1, 2], [1], 1, 0.0),
       ([1, 1, 1, 4, 2], [1, 2], 3, 0.5),
       ([1, 1, 1, 4, 2], [1, 2], 5, 1.0),
       ([1], [1], 5, 1.0),
       ([], [1], 5, 0.0),
    ],
    ids=["found_in_top_k", "found_only_below_k", "duplicated_count_once", "multi_page_all_found", "k_bigger_than_list", "gate_refused_everything"]
)
def test_recall_at_k_passes_different_cases(retrieved, expected, k, want):
    assert recall_at_k(retrieved, expected, k) == pytest.approx(want)

    
def test_recall_at_k_empty_expected_pages_should_raise():
    with pytest.raises(ValueError, match="expected_pages"):
        recall_at_k([], [], 3)


def test_recall_at_k_zero_k_should_raise():
    with pytest.raises(ValueError, match="k"):
        recall_at_k([], [1], 0)


@pytest.mark.parametrize(
    "retrieved, expected, want",
    [
       ([1, 2, 4], [1], 1.0),
       ([1, 1, 2, 4, 4], [2], 1/3),
       ([1, 2, 2, 1, 1], [4], 0.0),
       ([2, 2, 4, 1, 4], [1, 2], 1.0),
       ([2, 4, 4, 1, 2], [4], 0.5),
       ([], [1], 0.0),
    ],
    ids=["first_rank", "third_rank", "not_found", "any_expected_page_counts", "first_match_only", "gate_refused_everything"],
)
def test_reciprocal_rank_passes_different_cases(retrieved, expected, want):
    assert reciprocal_rank(retrieved, expected) == pytest.approx(want)


def test_reciprocal_rank_empty_expected_pages_should_raise():
    with pytest.raises(ValueError, match="expected_pages"):
        reciprocal_rank([], [])


@pytest.mark.parametrize(
        "k, want",
        [
            (3, 2/3),
            (1, 1.0),
        ],
        ids=["k3_two_of_three", "k1_top_is_right"]
)
def test_precision_at_k_counts_right_chunks_in_top_k(k, want):
    result = precision_at_k(Q14_RETRIEVED, Q14_EXPECTED, k)

    assert result == pytest.approx(want)


def test_precision_at_k_empty_retrieved_gives_zero():
    result = precision_at_k([], Q14_EXPECTED, 3)
    
    assert result == 0.0


def test_precision_at_k_zero_k_should_raise():
    with pytest.raises(ValueError, match="k should be"):
        precision_at_k(Q14_RETRIEVED, Q14_EXPECTED, 0)
