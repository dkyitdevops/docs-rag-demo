from pathlib import Path

import pytest

from rag.answer import MIN_SCORE, TOP_K, answer
from rag.embeddings import TfidfEmbedder
from rag.ingest import load_documents
from rag.store import ChunkStore

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"

OFF_TOPIC_QUESTIONS = [
    "Какая столица Австралии?",
    "Какая погода в Москве завтра?",
    "в",
    "Что такое квантовая запутанность?",
    "Расскажи анекдот про айтишника",
    "Курс доллара на сегодня",
]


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


def test_answer_includes_citations_and_calls_llm_once(tmp_path):
    store, embedder = _build_store(tmp_path)
    llm = FakeLLM()

    result = answer("Сколько дней составляет ежегодный отпуск?", store, embedder, llm)

    assert not result.refused
    assert len(llm.calls) == 1
    assert result.citations
    assert any(c.source == "hr_policy.docx" for c in result.citations)


def test_citation_includes_pdf_page_number(tmp_path):
    store, embedder = _build_store(tmp_path)
    llm = FakeLLM()

    question = "Сколько рейсов выполнила Веста Логистика во втором квартале 2026 года?"
    result = answer(question, store, embedder, llm)

    assert not result.refused
    pdf_citations = [c for c in result.citations if c.source == "shipping_report.pdf"]
    assert pdf_citations
    assert all(isinstance(c.page, int) and c.page > 0 for c in pdf_citations)


def test_citations_never_include_scores_below_min_score(tmp_path):
    """Поиск возвращает TOP_K результатов, но в контекст модели и в цитаты
    должно идти только то, что реально прошло порог — иначе демо цитирует
    случайные документы, не совпавшие с вопросом ни одним словом (флагманский
    вопрос из README сам по себе на это натыкается: часть TOP_K-результатов
    имеет нулевой скор)."""
    store, embedder = _build_store(tmp_path)
    question = "Сколько дней составляет ежегодный отпуск?"

    result = answer(question, store, embedder, None)

    query_vec = embedder.encode([question])[0]
    expected = [chunk for chunk, score in store.search(query_vec, k=TOP_K) if score >= MIN_SCORE]
    assert result.citations == expected


@pytest.mark.parametrize("question", OFF_TOPIC_QUESTIONS)
def test_off_topic_questions_are_refused_without_calling_llm(tmp_path, question):
    store, embedder = _build_store(tmp_path)
    llm = FakeLLM()

    result = answer(question, store, embedder, llm)

    assert result.refused, f"вопрос {question!r} не был отклонён"
    assert result.citations == []
    assert llm.calls == []  # ключевая гарантия демо: без обращения к модели


def test_search_only_mode_without_llm_still_returns_citations(tmp_path):
    store, embedder = _build_store(tmp_path)

    result = answer("Сколько дней составляет ежегодный отпуск?", store, embedder, None)

    assert not result.refused
    assert result.citations
