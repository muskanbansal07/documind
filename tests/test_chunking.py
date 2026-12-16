import string

import pytest

from documind.chunking import chunk_text


@pytest.mark.parametrize(
    ("text", "size", "overlap", "expected"),
    [
        ("", 10, 3, []),
        ("abc", 10, 3, ["abc"]),
        ("abcdefghij", 10, 3, ["abcdefghij"]),
        ("abcdefghijklmnopqrstuvwxyz", 10, 3, ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"]),
        ("abcdefghijklmnopqrst", 10, 4, ["abcdefghij", "ghijklmnop", "mnopqrst"])
    ],
    ids=["empty", "shorter_than_size", "exactly_size", "lesson_example", "check_question"]
)
def test_chunk_text(text, size, overlap, expected):
    assert chunk_text(text, size, overlap) == expected


@pytest.mark.parametrize(
    ("size", "overlap"),
    [
        (10, 10),
        (10, 11),
        (10, -1),
        (0, 0)
    ],
    ids=["overlap_equals_size", "overlap_bigger", "negative_overlap", "zero_size"]
)
def test_chunk_text_rejects_bad_settings(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", size, overlap)