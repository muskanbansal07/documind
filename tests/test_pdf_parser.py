import logging
from pathlib import Path

import pytest
from pypdf import PdfWriter

from documind.pdf_parser import clean_text, parse_pdf

SAMPLE_PDF = Path(__file__).parent.parent / "data" / "pdfs" / "library_guide.pdf"


@pytest.mark.parametrize(
    ("raw, expected"),
    [
        ("libr-\nary", "library"),
        ("open\nlate", "open late"),
        ("  a  b  ", "a b"),
        ("", ""),
        ("\n \n", ""),
        ("one-day pass", "one-day pass")
    ], 
    ids=["hyphen_join", "newline_to_space", "collapse_and_strip", "empty", "whitespace_only", "inline_hyphen_kept"]
)


def test_clean_text_handles_hyphenated_line_breaks_and_collapses_whitespaces(raw, expected):
    cleaned = clean_text(raw)
    assert cleaned == expected


def test_parse_pdf_skips_blank_page_and_numbers_from_one():
    result = parse_pdf(SAMPLE_PDF)
    assert [number for number, text in result] == [1, 2, 4]


def test_parse_pdf_joins_hyphenated_words():
    result = parse_pdf(SAMPLE_PDF)
    assert "library under any" in result[0][1]
    assert "soundproof" in result[2][1]


def test_parse_pdf_raises_for_pdf_without_text(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    blank_pdf = tmp_path / "blank.pdf"
    writer.write(blank_pdf)
    with pytest.raises(ValueError, match="OCR"):
        parse_pdf(blank_pdf)


def test_parse_pdf_warns_about_blank_pages(caplog):
    with caplog.at_level(logging.WARNING):
        parse_pdf(SAMPLE_PDF)
    assert "[3]" in caplog.text