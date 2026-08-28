from pathlib import Path

import pytest

from rag.answer import MIN_SCORE, TOP_K, answer
from rag.embeddings import TfidfEmbedder
from rag.ingest import load_documents
from rag.store import ChunkStore
from scripts.measure_separation import measure
from scripts.question_bank import OFF_TOPIC_QUESTIONS, RELEVANT_QUESTIONS

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"

# Известные ложные срабатывания и ложные отказы — пересчитываются из
# scripts/measure_separation.py (тот же прогон, что генерирует таблицу в
# README), а не вписаны руками: если правка кода уберёт протечку или добавит
# новую, эти списки сдвинутся сами, а не разойдутся молча с фактическим
# поведением answer(). Обратная сторона: список, выведенный из того же кода,
# который он проверяет, упасть не может — он может только измениться, и
# параметризация ниже сожмётся вместе с ним. Поэтому размер каждого списка
# ограничен сверху отдельными тестами (см. ниже).
_MEASURED = measure()
KNOWN_FALSE_POSITIVES = {q for q, _ in _MEASURED["false_positives"]}
KNOWN_FALSE_NEGATIVES = {q for q, _ in _MEASURED["false_negatives"]}

MAX_FALSE_POSITIVES = 8
MAX_FALSE_NEGATIVES = 9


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
    results = store.search(query_vec, k=TOP_K)
    expected = [chunk for chunk, score in results if score >= MIN_SCORE]
    assert result.citations == expected


@pytest.mark.parametrize(
    "question", [q for q in OFF_TOPIC_QUESTIONS if q not in KNOWN_FALSE_POSITIVES]
)
def test_off_topic_questions_are_refused_without_calling_llm(tmp_path, question):
    store, embedder = _build_store(tmp_path)
    llm = FakeLLM()

    result = answer(question, store, embedder, llm)

    assert result.refused, f"вопрос {question!r} не был отклонён"
    assert result.citations == []
    assert llm.calls == []  # ключевая гарантия демо: без обращения к модели


def test_known_false_positives_are_pinned_not_hidden(tmp_path):
    """Полного разделения офтопика и релевантных вопросов достичь не удалось
    (см. README «Что может пойти не так») — эти вопросы лексически
    неотличимы от настоящего совпадения при текущем подходе. Тест фиксирует
    остаток явно, а не прячет его. Список пересчитан из
    scripts/measure_separation.py — это пин конкретных вопросов на сегодня,
    не доказательство какого-либо конкретного механизма защиты."""
    store, embedder = _build_store(tmp_path)
    for question in KNOWN_FALSE_POSITIVES:
        result = answer(question, store, embedder, FakeLLM())
        assert not result.refused, f"{question!r} перестал быть известной протечкой — обнови README"


@pytest.mark.parametrize(
    "question", [q for q in RELEVANT_QUESTIONS if q not in KNOWN_FALSE_NEGATIVES]
)
def test_relevant_questions_are_answered_not_refused(tmp_path, question):
    store, embedder = _build_store(tmp_path)
    llm = FakeLLM()

    result = answer(question, store, embedder, llm)

    assert not result.refused, f"вопрос {question!r} отклонён, хотя он по корпусу"
    assert result.citations


def test_false_negatives_do_not_grow():
    """Часть реальных вопросов контрольной выборки отклоняется — короткие
    вопросы про то, что лежит в длинном чанке (см. README «Что может пойти
    не так»). Ограничение сверху, а не равенство конкретному списку: список
    выводится из того же измерения, поэтому меняется молча, а число —
    нет."""
    assert len(KNOWN_FALSE_NEGATIVES) <= MAX_FALSE_NEGATIVES, sorted(KNOWN_FALSE_NEGATIVES)


def test_false_positives_do_not_grow():
    """Парный страж для протечек: параметризованные тесты выше исключают
    известные протечки из прогона, поэтому сами по себе на росте их числа
    не падают — падает этот."""
    assert len(KNOWN_FALSE_POSITIVES) <= MAX_FALSE_POSITIVES, sorted(KNOWN_FALSE_POSITIVES)


def test_search_only_mode_without_llm_still_returns_citations(tmp_path):
    store, embedder = _build_store(tmp_path)

    result = answer("Сколько дней составляет ежегодный отпуск?", store, embedder, None)

    assert not result.refused
    assert result.citations
