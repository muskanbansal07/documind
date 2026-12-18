import sys
from dataclasses import dataclass, replace

from google import genai

from documind.config import load_config
from documind.db import get_connection
from documind.embed import embed_texts
from documind.fusion import rrf_fuse
from documind.similarity import normalize_rows

MIN_SCORE = 0.55 # Off-topic question scores 0.51, real one >= 0.59. Tune with evals


@dataclass(frozen=True)
class RetrievedChunk:
    """One chunk returned by vector search, with its citation info and similarity score."""
    chunk_id: int
    filename: str
    page_number: int
    content: str
    score: float


def search_chunks(conn, query_vector, k: int = 5, min_score: float = 0.0) -> list[RetrievedChunk]:
    """Return up to k chunks closest to query_vector, dropping any with score below min_score."""

    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    
    rows = conn.execute(
        "SELECT c.id, d.filename, c.page_number, c.content, "
        "c.embedding <=> %s AS distance "
        "FROM chunks c "
        "JOIN documents d ON c.document_id = d.id "
        "ORDER BY c.embedding <=> %s "
        "LIMIT %s",
        (query_vector, query_vector, k),
    ).fetchall()

    chunks = []
    for chunk_id, filename, page_number, content, distance in rows:
        score = 1 - distance
        if score < min_score:
            continue
        chunks.append(RetrievedChunk(chunk_id=chunk_id, filename=filename, page_number=page_number, content=content, score=score))
    return chunks


def keyword_search(conn, query: str, k: int = 20) -> list[RetrievedChunk]:
    """Return up to k chunks that contain all the query words, ranked by ts_rank_cd."""

    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    
    rows = conn.execute(
        "SELECT c.id, d.filename, c.page_number, c.content, "
        "ts_rank_cd(c.tsv, q) AS score "
        "FROM chunks c "
        "JOIN documents d ON c.document_id = d.id "
        "CROSS JOIN websearch_to_tsquery('english', %s) AS q "
        "WHERE c.tsv @@ q "
        "ORDER BY score DESC, c.id "
        "LIMIT %s",
        (query, k),
    ).fetchall()

    chunks = []
    for chunk_id, filename, page_number, content, score in rows:
        chunks.append(RetrievedChunk(chunk_id=chunk_id, filename=filename, page_number=page_number, content=content, score=score))
    return chunks


def retrieve(conn, client, question: str, k: int = 5, min_score: float = MIN_SCORE) -> list[RetrievedChunk]:
    """Embed the question and return up to k matching chunks scoring at least min_score."""

    query_vector = normalize_rows(
        embed_texts(client, [question], "RETRIEVAL_QUERY")
    )[0]

    return search_chunks(conn, query_vector, k=k, min_score=min_score)


def hybrid_retrieve(conn, client, question: str, k: int = 5, candidates: int = 20, min_score: float = MIN_SCORE) -> list[RetrievedChunk]:
    """Gate vector and keyword results separately, fuse them with RRF, and return the top k chunks."""
    vector_chunks = retrieve(conn, client, question, k=candidates, min_score=min_score) 
    keyword_chunks = keyword_search(conn, question, k=candidates) 

    lookup = {chunk.chunk_id: chunk for chunk in keyword_chunks + vector_chunks}

    fused = rrf_fuse([
        [chunk.chunk_id for chunk in vector_chunks],
        [chunk.chunk_id for chunk in keyword_chunks]
    ])[:k]

    return [replace(lookup[chunk_id], score=rrf_score) for chunk_id, rrf_score in fused]


def main() -> None:
    question = sys.argv[1]
    api_key, _ = load_config()
    client = genai.Client(api_key=api_key)

    with get_connection() as conn:
        vector_results = retrieve(conn, client, question)
        hybrid_results = hybrid_retrieve(conn, client, question)

    print("---vector---")
    for chunk in vector_results:
        print(f"{chunk.score:.3f}, {chunk.filename}, {chunk.page_number}, {chunk.content[:80]}")

    print("---hybrid---")
    for chunk in hybrid_results:
        print(f"{chunk.score:.3f}, {chunk.filename}, {chunk.page_number}, {chunk.content[:80]}")


if __name__ == "__main__":
    main()