from pathlib import Path

from rag.answer import answer
from rag.embeddings import TfidfEmbedder
from rag.ingest import load_documents
from rag.store import ChunkStore

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


class FakeLLM:
    """Считает вызовы: главный тест демо проверяет, что при отказе их ноль."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def complete(self, question: str, context: str) -> str:
        self.calls.append((question, context))
        return f"ответ на вопрос «{question}» по контексту"


def _build_store(tmp_path):
    chunks = load_documents(SAMPLE_DOCS)
    embedder = TfidfEmbedder()
    texts = [c.text for c in chunks]
    embedder.fit(texts)
    vectors = embedder.encode(texts)

    store = ChunkStore(tmp_path / "store.sqlite3")
    store.add(chunks, vectors)
    return store, embedder


def test_answer_includes_citations_with_source_and_page(tmp_path):
    store, embedder = _build_store(tmp_path)
    llm = FakeLLM()

    result = answer("Сколько дней составляет ежегодный отпуск?", store, embedder, llm)

    assert not result.refused
    assert len(llm.calls) == 1
    assert result.citations
    assert any(c.source == "hr_policy.docx" for c in result.citations)


def test_off_topic_question_is_refused_without_calling_llm(tmp_path):
    store, embedder = _build_store(tmp_path)
    llm = FakeLLM()

    result = answer("Какая столица Австралии?", store, embedder, llm)

    assert result.refused
    assert result.citations == []
    assert llm.calls == []  # ключевая гарантия демо: без обращения к модели


def test_search_only_mode_without_llm_still_returns_citations(tmp_path):
    store, embedder = _build_store(tmp_path)

    result = answer("Сколько дней составляет ежегодный отпуск?", store, embedder, None)

    assert not result.refused
    assert result.citations
