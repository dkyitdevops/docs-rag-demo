from pathlib import Path

import pytest

from rag.ingest import IngestError, load_documents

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
