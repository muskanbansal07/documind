"""Embed the sentences ONCE and cache the vectors on disk."""

import hashlib
import json
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

from documind.config import load_config
from documind.similarity import normalize_rows

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
SENTENCES_PATH = Path("data/sentences.txt")
CACHE_PATH = Path("data/embeddings.npy")
META_PATH = Path("data/embeddings_meta.json")


def load_sentences(path: Path = SENTENCES_PATH) -> list[str]:
    """Return the non-empty, non-comment lines of the file, stripped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    stripped = [line.strip() for line in lines]
    return [line for line in stripped if line and not line.startswith("#")]


def embed_texts(client, texts: list[str], task_type: str) -> np.ndarray:
    """Embed ALL texts in ONE API call."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIM
        ),
    )

    vectors = [e.values for e in result.embeddings]

    if len(vectors) != len(texts):
        raise RuntimeError(f"expected {len(texts)} vectors, got {len(vectors)}")
    
    return np.array(vectors, dtype=float)


def fingerprint(sentences: list[str]) -> dict:
    """What the cache was built from. If ANY of this changes, the cache is stale."""
    text_hash = hashlib.sha256("\n".join(sentences).encode("utf-8")).hexdigest()
    return {"model": EMBED_MODEL, "dim": EMBED_DIM, "count": len(sentences), "text_hash": text_hash}


def build_index(client, sentences: list[str]) -> np.ndarray:
    """Return the normalized (N, EMBED_DIM) matrix, from cache if it is still valid."""
    expected = fingerprint(sentences)

    if CACHE_PATH.exists() and META_PATH.exists():
        saved = json.loads(META_PATH.read_text(encoding="utf-8"))
        
        if saved == expected:
            print("Loaded cached embeddings")
            return np.load(CACHE_PATH)

    print(f"Embedding {len(sentences)} sentences with the API...")

    vectors = embed_texts(client, sentences, "RETRIEVAL_DOCUMENT")
    index = normalize_rows(vectors)

    np.save(CACHE_PATH, index)
    META_PATH.write_text(json.dumps(expected), encoding="utf-8")

    return index


def main() -> None:
    api_key, _ = load_config()
    client = genai.Client(api_key=api_key)
    sentences = load_sentences()
    index = build_index(client, sentences)
    print(f"Index ready: {index.shape}")


if __name__ == "__main__":
    main()
