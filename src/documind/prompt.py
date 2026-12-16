"""Build the grounded RAG prompt from a question and retrieved chunks."""

import re

from documind.retrieve import RetrievedChunk

_TAG_PATTERN = re.compile(r"<\s*/?\s*chunk\b[^>]*>", re.IGNORECASE)

REFUSAL = "I don't know based on the documents."


def _neutralize(text: str) -> str:
    """Remove every chunk tag from text, repeating until none are left."""
    while _TAG_PATTERN.search(text):
        text = _TAG_PATTERN.sub("", text)
    return text


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Build the grounded prompt: numbered chunk sources (from 1), then the question last."""
    if not chunks:
        raise ValueError("Pass at least one chunk.")

    blocks = []
    
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(f'<chunk id="{i}" page="{chunk.page_number}">\n{_neutralize(chunk.content)}\n</chunk>')
    sources = "\n\n".join(blocks)

    return f"{sources}\n\nQuestion: {question}"