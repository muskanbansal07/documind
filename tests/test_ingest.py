from unittest.mock import MagicMock, Mock

from documind.ingest import build_chunks, ingest_pdf


def test_build_chunks_index_continues_across_pages():
    pages = [(1, "hello"), (2, "world")]
    result = build_chunks(pages, size=300, overlap=50)
    assert result == [(1, 0, "hello"), (2, 1, "world")]


def test_build_chunks_skips_empty_page():
    pages = [(1, "hello"), (2, ""), (3, "world")]
    result = build_chunks(pages, size=300, overlap=50)
    assert result == [(1, 0, "hello"), (3, 1, "world")]


def test_ingest_pdf_skips_already_stored_file(tmp_path, monkeypatch):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"hello world.")
    conn = MagicMock()
    conn.__enter__.return_value = conn
    conn.execute.return_value.fetchone.return_value = (7,)
    fake_embed = Mock()
    monkeypatch.setattr("documind.ingest.embed_texts", fake_embed)
    result = ingest_pdf(lambda: conn, None, path)
    assert result == 0
    fake_embed.assert_not_called()
    conn.execute.assert_called_once()