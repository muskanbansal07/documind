from types import SimpleNamespace

import pytest

from documind import embed
from documind.embed import EMBED_DIM, embed_texts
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
def test_embed_texts_makes_one_call_for_small_input(fake_client):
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


def test_embed_texts_splits_into_batches(fake_client, monkeypatch):
    monkeypatch.setattr(embed, "BATCH_SIZE", 2)
    texts = list(VECTORS)

    sleeps = []
    monkeypatch.setattr(embed.time, "sleep", sleeps.append)

    vectors = embed_texts(fake_client, texts, "RETRIEVAL_DOCUMENT")
    calls = fake_client.models.calls

    assert [len(call["contents"]) for call in calls] == [2, 2, 1]
    assert vectors.shape == (5, 3)
    assert vectors[-1].tolist() == VECTORS[texts[-1]]
    assert sleeps == [embed.PAUSE_SECONDS, embed.PAUSE_SECONDS]