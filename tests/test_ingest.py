import zipfile
from pathlib import Path

import pytest
from pypdf import PdfWriter

from rag.ingest import MAX_PDF_PAGES, IngestError, load_documents

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


def test_loads_md_docx_and_pdf_with_page_metadata():
    chunks = load_documents(SAMPLE_DOCS)

    sources = {c.source for c in chunks}
    assert sources == {"company_overview.md", "hr_policy.docx", "shipping_report.pdf"}

    md_chunks = [c for c in chunks if c.source == "company_overview.md"]
    assert md_chunks
    assert all(c.page is None for c in md_chunks)

    docx_chunks = [c for c in chunks if c.source == "hr_policy.docx"]
    assert docx_chunks
    assert all(c.page is None for c in docx_chunks)
    assert any("отпуск" in c.text.lower() for c in docx_chunks)

    pdf_chunks = [c for c in chunks if c.source == "shipping_report.pdf"]
    assert {c.page for c in pdf_chunks} == {1, 2, 3}


def test_file_larger_than_limit_raises(tmp_path):
    big = tmp_path / "big.md"
    big.write_text("x" * 100)

    with pytest.raises(IngestError):
        load_documents(tmp_path, max_bytes=50)


def test_too_many_files_raises(tmp_path):
    for i in range(5):
        (tmp_path / f"doc{i}.md").write_text("текст документа")

    with pytest.raises(IngestError):
        load_documents(tmp_path, max_files=3)


def test_uppercase_suffix_is_not_ignored(tmp_path):
    (tmp_path / "doc.MD").write_text("текст в файле с заглавным расширением")

    chunks = load_documents(tmp_path)

    assert chunks and chunks[0].source == "doc.MD"


def test_broken_encoding_md_raises_ingest_error_not_unicode_error(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_bytes("текст в cp1251".encode("cp1251"))

    with pytest.raises(IngestError):
        load_documents(tmp_path)


def test_corrupted_pdf_raises_ingest_error(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 not actually a valid pdf stream")

    with pytest.raises(IngestError):
        load_documents(tmp_path)


def test_corrupted_docx_raises_ingest_error(tmp_path):
    bad = tmp_path / "bad.docx"
    bad.write_bytes(b"this is not a zip archive at all")

    with pytest.raises(IngestError):
        load_documents(tmp_path)


def test_docx_zip_bomb_is_rejected_by_uncompressed_size(tmp_path):
    bomb = tmp_path / "bomb.docx"
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "A" * 15_000_000)

    # на диске файл маленький — лимит на сжатый размер его бы пропустил
    assert bomb.stat().st_size < 1_000_000

    with pytest.raises(IngestError):
        load_documents(tmp_path, max_bytes=10_000_000)


def test_pdf_with_too_many_pages_is_rejected(tmp_path):
    writer = PdfWriter()
    for _ in range(MAX_PDF_PAGES + 1):
        writer.add_blank_page(width=72, height=72)
    pdf_path = tmp_path / "huge.pdf"
    with pdf_path.open("wb") as f:
        writer.write(f)

    with pytest.raises(IngestError):
        load_documents(tmp_path)
