import pytest

from documind.fusion import rrf_fuse


def test_single_list_keeps_order_with_reciprocal_rank_scores():
    result = rrf_fuse([[10, 20]], k=60)
    assert result == [(10, 1/61), (20, 1/62)]


def test_chunk_in_both_lists_ranks_first():
    result = rrf_fuse([[1, 2, 3], [3, 4]], k=60)
    ids = [chunk_id for chunk_id, _ in result]
    scores = [score for _, score in result]
    assert ids == [3, 1, 2, 4]
    assert scores == pytest.approx([1/63 + 1/61, 1/61, 1/62, 1/62])


def test_empty_rankings_return_empty_list():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []
