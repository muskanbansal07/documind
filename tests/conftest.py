"""Shared helper functions."""

import pytest

from documind.retrieve import RetrievedChunk


@pytest.fixture
def make_chunk():
    """Build a RetrievedChunk with test defaults (filename guide.pdf, score 0.9)."""
    def _make(chunk_id, page, content):
        return RetrievedChunk(chunk_id=chunk_id, filename="guide.pdf", page_number=page, content=content, score=0.9)
    return _make