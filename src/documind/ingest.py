import time
import os
import hashlib
from pathlib import Path

from google import genai

from documind.config import load_config
from documind.db import get_connection
from documind.embed import embed_texts, PAUSE_SECONDS
from documind.chunking import chunk_text
from documind.pdf_parser import parse_pdf
from documind.similarity import normalize_rows

PDF_DIR = Path(os.environ.get("DOCUMIND_PDF_DIR", "data/pdfs"))
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


def file_hash(path: Path) -> str:
    """Returns the hash string of the file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_chunks(pages: list[tuple[int, str]], size: int, overlap: int) -> list[tuple[int, int, str]]:
    """Output a (page_number, chunk_index, content) tuple per chunk, for the whole document."""
    chunk_index = 0
    chunks = []

    for page_number, text in pages:
        for chunk in chunk_text(text, size, overlap):
            chunks.append((page_number, chunk_index, chunk))
            chunk_index += 1
    return chunks


def ingest_pdf(conn, client, path: Path) -> int:
    """Parse, chunk, embed and store one PDF. Returns the number of chunks stored, or 0 if the file is already ingested."""
    content_hash = file_hash(path)
    result = conn.execute("SELECT id FROM documents WHERE content_hash = %s", (content_hash,)).fetchone()
    if result is not None:
        print(f"{path.name} already ingested (document {result[0]}), skipping.")
        return 0

    chunks = build_chunks(parse_pdf(path), CHUNK_SIZE, CHUNK_OVERLAP)

    texts = [chunk for _, _, chunk in chunks]

    vectors = normalize_rows(embed_texts(client, texts, "RETRIEVAL_DOCUMENT"))
    
    with conn.transaction():
        document_id = conn.execute(
            "INSERT INTO documents (filename, content_hash) VALUES (%s, %s)  RETURNING id",
            (path.name, content_hash),
        ).fetchone()[0]

        for (page_number, chunk_index, content), vector in zip(chunks, vectors):
            conn.execute(
                "INSERT INTO chunks (document_id, page_number, chunk_index, content, embedding)"
                "VALUES (%s, %s, %s, %s, %s)",
                (document_id, page_number, chunk_index, content, vector),
            )

    return len(chunks)


def main() -> None:
    api_key, _ = load_config()
    client = genai.Client(api_key=api_key)
    with get_connection(autocommit=True) as conn:
        for pdf in sorted(PDF_DIR.glob("*.pdf")):
            count = ingest_pdf(conn, client, pdf)
            if count > 0:
                print(f"Stored {count} chunks from {pdf.name}.")
                time.sleep(PAUSE_SECONDS)


if __name__ == "__main__":
    main()







