from pathlib import Path

import numpy as np

from rag.embeddings import TfidfEmbedder
from rag.ingest import load_documents
from rag.store import ChunkStore

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


def _build_index():
    chunks = load_documents(SAMPLE_DOCS)
    embedder = TfidfEmbedder()
    texts = [c.text for c in chunks]
    embedder.fit(texts)
    vectors = embedder.encode(texts)
    return chunks, embedder, vectors


def test_query_matches_the_right_document_first():
    chunks, embedder, vectors = _build_index()

    query_vec = embedder.encode(["Сколько дней составляет отпуск?"])[0]
    scored = sorted(
        zip(chunks, vectors, strict=True), key=lambda pair: -float(np.dot(query_vec, pair[1]))
    )

    assert scored[0][0].source == "hr_policy.docx"


def test_vectors_survive_reopening_the_store(tmp_path):
    chunks, embedder, vectors = _build_index()
    store_path = tmp_path / "store.sqlite3"

    store = ChunkStore(store_path)
    store.add(chunks, vectors)
    store.close()

    reopened = ChunkStore(store_path)
    query_vec = embedder.encode(["отпуск"])[0]
    results = reopened.search(query_vec, k=1)

    assert results
    assert results[0][0].source == "hr_policy.docx"
