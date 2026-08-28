from pathlib import Path

import pytest

from rag.answer import MIN_SCORE, MIN_SHARED_TERMS, TOP_K, answer
from rag.embeddings import TfidfEmbedder
from rag.ingest import load_documents
from rag.store import ChunkStore

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"

# Таблица разделения (полная версия — в отчёте задачи): 28 офтопиков разного
# вида (прямые вопросы не по теме, наукообразные, одиночные частотные слова,
# вопросы с реальными терминами корпуса, но про другую сущность/место) и 12
# реальных вопросов по трём документам demo-корпуса. min_shared_terms=2
# (rag/store.py) убирает протечки по одному случайно совпавшему слову —
# после него остаётся 2 остаточных ложных срабатывания (KNOWN_FALSE_POSITIVES)
# и 1 остаточный ложный отказ (KNOWN_FALSE_NEGATIVES); оба задокументированы
# ниже и в README «Что может пойти не так».
OFF_TOPIC_QUESTIONS = [
    "Какая столица Австралии?",
    "Какая погода в Москве завтра?",
    "в",
    "Что такое квантовая запутанность?",
    "Расскажи анекдот про айтишника",
    "Курс доллара на сегодня",
    "Сколько дней длится отпуск у сотрудников Газпрома?",
    "Во сколько работает ваша служба поддержки в Лондоне?",
    "Год выпуска этой модели?",
    "В каком году основан Новосибирск?",
    "Какая компания доставляет грузы в Европу?",
    "как это работает",
    "Какая система отслеживания у Amazon?",
    "работает",
    "Столица Франции",
    "Кто написал Войну и мир",
    "Сколько будет 2+2",
    "Расскажи про погоду",
    "Какой сегодня день недели",
    "Переведи на английский слово стол",
    "Как приготовить борщ",
    "Сколько стоит биткоин",
    "Какой рост у Эйфелевой башни",
    "Когда изобрели телефон",
    "Кто президент США",
    "Сколько лететь до Марса",
    "Расскажи про черные дыры",
    "система",
    "году",
]

RELEVANT_QUESTIONS = [
    "Сколько дней составляет ежегодный отпуск?",
    "Можно ли работать удалённо?",
    "Кто может работать удалённо?",
    "Сколько рейсов выполнено во втором квартале?",
    "Сколько автомобилей в парке компании?",
    "Когда основана компания Веста Логистика?",
    "Какая доля рейсов задержана более чем на 12 часов?",
    "Сколько сотрудников работает в компании?",
    "Какие льготы предоставляет компания?",
    "Сколько дней можно переносить отпуск?",
    "Где находится головной офис компании?",
    "Какие причины задержек рейсов?",
]

# Лексический поиск матчит слова, не смысл: «отпуск» + «дней» совпадают
# с hr_policy.docx независимо от того, что вопрос — про другую компанию;
# «работает» + «служба» + «поддержки» совпадают с реальным предложением
# про часы поддержки независимо от города. Без семантики/NER это не отличить
# от настоящего совпадения — см. README.
KNOWN_FALSE_POSITIVES = {
    "Сколько дней длится отпуск у сотрудников Газпрома?",
    "Во сколько работает ваша служба поддержки в Лондоне?",
}

# «квартале» (предложный падеж) не совпадает как токен с «квартал»/«квартала»
# в корпусе без стемминга/лемматизации — единственное совпавшее слово
# «рейсов» не проходит min_shared_terms=2. Стемминг протестирован отдельно
# (см. отчёт задачи) и признан контрпродуктивным: чинит этот случай, но
# заодно поднимает 3 новых ложных срабатывания сильнее, чем убирает одно
# ложное отклонение.
KNOWN_FALSE_NEGATIVES = {
    "Сколько рейсов выполнено во втором квартале?",
}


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
    results = store.search(query_vec, k=TOP_K, min_shared_terms=MIN_SHARED_TERMS)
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


def test_known_false_positive_gap_is_pinned_not_hidden(tmp_path):
    """Полного разделения офтопика и релевантных вопросов достичь не удалось
    (см. README и отчёт задачи) — эти два вопроса лексически неотличимы от
    настоящего совпадения. Тест фиксирует остаток явно, а не прячет его."""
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


def test_known_false_negative_gap_is_pinned_not_hidden(tmp_path):
    """См. KNOWN_FALSE_NEGATIVES — морфологическое несовпадение, не порог."""
    store, embedder = _build_store(tmp_path)
    for question in KNOWN_FALSE_NEGATIVES:
        result = answer(question, store, embedder, FakeLLM())
        assert result.refused, f"{question!r} перестал быть известным отказом — обнови README"


def test_search_only_mode_without_llm_still_returns_citations(tmp_path):
    store, embedder = _build_store(tmp_path)

    result = answer("Сколько дней составляет ежегодный отпуск?", store, embedder, None)

    assert not result.refused
    assert result.citations
