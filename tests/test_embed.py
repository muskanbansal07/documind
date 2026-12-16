from types import SimpleNamespace

import numpy as np
import pytest

from documind import embed
from documind.embed import EMBED_DIM, build_index, embed_texts
from documind.similarity import normalize_rows

# directions mean [animal, food, space]
VECTORS = {
    "cats sleep a lot":     [1.0, 0.0, 0.0],
    "pizza with cheese":    [0.0, 1.0, 0.0],
    "rockets reach orbit":  [0.0, 0.0, 1.0],
    "kittens are cute":     [0.9, 0.1, 0.0],
    "what's for dinner":    [0.1, 0.9, 0.0],
}

DOCS = ["cats sleep a lot", "pizza with cheese", "rockets reach orbit"]


class FakeModels:
    """Pretends to be client.models."""
    def __init__(self, drop_last: bool = False):
        self.calls = []
        self.drop_last = drop_last

    def embed_content(self, model, contents, config):
        self.calls.append({
            "model": model,
            "contents": list(contents),
            "task_type": config.task_type,
            "dim": config.output_dimensionality,
        })
        embeddings = [SimpleNamespace(values=VECTORS[text]) for text in contents]
        if self.drop_last:
            embeddings = embeddings[:-1]
        return SimpleNamespace(embeddings=embeddings)


class FakeClient:
    def __init__(self, drop_last: bool = False):
        self.models = FakeModels(drop_last)


@pytest.fixture
def fake_client():
    return FakeClient()


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    """Point the cache files at a temp folder, so tests never touch your real data/cache."""
    monkeypatch.setattr(embed, "CACHE_PATH", tmp_path / "embeddings.npy")
    monkeypatch.setattr(embed, "META_PATH", tmp_path / "embeddings_meta.json")
    
def test_embed_texts_makes_one_call_for_all(fake_client):
    vectors = embed_texts(fake_client, DOCS, "RETRIEVAL_DOCUMENT")
    calls = fake_client.models.calls
    assert len(calls) == 1
    assert calls[0]["task_type"] == "RETRIEVAL_DOCUMENT"
    assert calls[0]["dim"] == EMBED_DIM
    assert vectors.shape == (3, 3)

def test_embed_texts_raises_if_count_mismatch():
    client = FakeClient(drop_last=True)
    with pytest.raises(RuntimeError, match="expected"):
        embed_texts(client, DOCS, "RETRIEVAL_DOCUMENT")


def test_build_index_uses_cache_second_time(fake_client, tmp_cache):
    first = build_index(fake_client, DOCS)
    second = build_index(fake_client, DOCS)
    calls = fake_client.models.calls
    assert len(calls) == 1
    assert np.allclose(first, second)

def test_build_index_rebuilds_when_sentences_change(fake_client, tmp_cache):
    build_index(fake_client, DOCS)
    rebuilt = build_index(fake_client, DOCS[:2]) # one sentence removed
    calls = fake_client.models.calls
    assert len(calls) == 2
    assert rebuilt.shape == (2, 3)
