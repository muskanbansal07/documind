"""Embed texts in batches of BATCH_SIZE, one API call per batch."""

import time

import numpy as np
from google.genai import types

from documind.config import load_config
from documind.similarity import normalize_rows

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
BATCH_SIZE = 100
PAUSE_SECONDS = 60 # free tier: 100 embedded texts per minute


def embed_texts(client, texts: list[str], task_type: str) -> np.ndarray:
    """Embed texts in batches of BATCH_SIZE, one API call per batch."""
    vectors = []

    for i in range(0, len(texts), BATCH_SIZE):
        if i > 0:
            time.sleep(PAUSE_SECONDS)

        batch = texts[i:i + BATCH_SIZE]

        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBED_DIM
            ),
        )

        vectors.extend([e.values for e in result.embeddings])

    if len(vectors) != len(texts):
        raise RuntimeError(f"expected {len(texts)} vectors, got {len(vectors)}")
    
    return np.array(vectors, dtype=float)
