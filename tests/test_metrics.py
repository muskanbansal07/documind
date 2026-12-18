import pytest
from documind.metrics import recall_at_k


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