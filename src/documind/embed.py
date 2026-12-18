"""Embed texts with Gemini in one batch call."""

import numpy as np
from google.genai import types

from documind.config import load_config
from documind.similarity import normalize_rows

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768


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
