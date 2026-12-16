"""Answer a question from retrieved chunks with validated page citations."""

import logging

from pydantic import BaseModel

from documind.retrieve import RetrievedChunk

logger = logging.getLogger(__name__)


class LLMAnswer(BaseModel):
    """Raw structured reply from Gemini. Untrusted: cited_ids may be invented."""
    answer: str
    cited_ids: list[int]


class Source(BaseModel):
    """One citation shown to the user: which document and page."""
    document: str
    page: int


class Answer(BaseModel):
    """Final validated answer returned to the user, with real source pages only. """
    answer: str
    sources: list[Source]


def validate_citations(cited_ids: list[int], chunks: list[RetrievedChunk]) -> list[Source]:
    """Map the model's cited ids (1 based) to unique Sources."""
    sources = []
    seen = set()

    for n in cited_ids:
        if not 1 <= n <= len(chunks):
            logger.warning("Valid range is 1 to %s, got %s", len(chunks), n)
            continue

        chunk = chunks[n - 1]
        key = (chunk.filename, chunk.page_number)

        if key in seen:
            continue
        seen.add(key)

        sources.append(Source(document=chunk.filename, page=chunk.page_number))
    return sources