"""Числа в разделе README «Что может пойти не так» не редактируются руками —
их печатает scripts/measure_separation.py. Этот тест перегоняет скрипт
заново и падает, если содержимое между маркерами разошлось с README:
разошлось — значит кто-то поправил число руками либо забыл перегенерировать
после правки scripts/question_bank.py."""

from pathlib import Path

from rag.embeddings import TfidfEmbedder, _stemmer, _tokenize
from scripts.measure_separation import (
    END_MARKER,
    START_MARKER,
    _build_index,
    _score,
    measure,
    render_markdown,
)

README = Path(__file__).resolve().parent.parent / "README.md"


def test_readme_calibration_block_matches_live_measurement():
    readme_text = README.read_text()
    start = readme_text.index(START_MARKER)
    end = readme_text.index(END_MARKER) + len(END_MARKER)
    embedded = readme_text[start:end]

    expected = render_markdown(measure())

    assert embedded == expected, (
        "README «Что может пойти не так» разошёлся с выводом "
        "scripts/measure_separation.py — перегенерируй блок командой "
        "`.venv/bin/python -m scripts.measure_separation --write`, "
        "а не правь числа руками"
    )


# Числа, процитированные в README прозой, — вне блока между маркерами, и
# сами по себе не перегенерируются. Тест держит их на месте: разошлись —
# правь README, а не эти значения.
def test_readme_prose_numbers_hold():
    store, embedder = _build_index()

    assert len(embedder.vocabulary) == 173  # «словарь трёх demo-документов»

    idf = {t: embedder.idf[i] for t, i in embedder.vocabulary.items()}
    assert round(idf["филиал"], 2) == 2.39
    assert round(idf["год"], 2) == 1.47
    assert idf["филиал"] == embedder.idf.max()  # «термин с максимальным idf»
    assert round(embedder.idf.min(), 2) == 1.47  # «диапазон idf между 1.47 и 2.39»

    lengths = {
        (chunk.source, chunk.index): len(_tokenize(chunk.text))
        for chunk, _ in store.search({}, k=100)
    }
    assert lengths[("company_overview.md", 0)] == 80  # чанк с «филиалом»
    assert lengths[("shipping_report.pdf", 0)] == 33  # чанк с «годом»

    # README называет расхождение стеблей у существительных на «-ал»
    assert _stemmer.stemWords(["квартал", "квартале"]) == ["кварта", "квартал"]
    assert _stemmer.stemWords(["филиал", "филиалы"]) == ["филиа", "филиал"]

    scores = {q: round(_score(store, embedder, q), 4) for q in (
        "Сколько дней составляет ежегодный отпуск?",
        "Сколько дней составляет ежегодный отпуcк?",  # латинская «c» в «отпуcк»
        "Сколько дней длится ежегодный отдых?",
    )}
    assert list(scores.values()) == [0.3861, 0.1294, 0.0767]


def test_readme_claim_that_oov_penalty_trades_leaks_for_refusals(monkeypatch):
    """README объясняет, зачем нужен штраф за незнакомые слова, и чего он
    стоит. Обе половины утверждения — числа: без штрафа протечек больше,
    ложных отказов меньше. Штраф выключается обнулением _oov_idf, код при
    этом не трогается."""
    with_penalty = measure()
    monkeypatch.setattr(TfidfEmbedder, "_oov_idf", lambda self: 0.0)
    without_penalty = measure()

    assert len(with_penalty["false_positives"]) == 8
    assert len(with_penalty["false_negatives"]) == 9
    assert len(without_penalty["false_positives"]) == 12
    assert len(without_penalty["false_negatives"]) == 1
