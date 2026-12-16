import sys

from google import genai

from documind.config import load_config
from documind.db import get_connection
from documind.embed import embed_texts
from documind.similarity import normalize_rows


def search_chunks(conn, query_vector, k: int = 5) -> list[tuple]:
    """Return the k chunks closest to query_vector"""
    return conn.execute(
        "SELECT d.filename, c.page_number, c.content, "
        "c.embedding <=> %s AS distance "
        "FROM chunks c "
        "JOIN documents d ON c.document_id = d.id "
        "ORDER BY c.embedding <=> %s "
        "LIMIT %s",
        (query_vector, query_vector, k),
    ).fetchall()


def main() -> None:
    question = sys.argv[1]
    api_key, _ = load_config()
    client = genai.Client(api_key=api_key)
    query_vector = normalize_rows(
        embed_texts(client, [question], "RETRIEVAL_QUERY")
    )[0]

    with get_connection() as conn:
        results = search_chunks(conn, query_vector)

    for filename, page_number, content, distance in results:
        print(f"{distance:.3f}  {filename} p.{page_number} {content[:80]}")


if __name__ == "__main__":
    main()