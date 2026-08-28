"""Генератор калибровочной таблицы для README.

Прогоняет контрольную выборку (`scripts/question_bank.py`) через реальный
поиск (`TfidfEmbedder` + `ChunkStore`, тот же путь, что использует `answer()`)
и печатает markdown-блок с фактическими числами. README не хранит числа
руками — между маркерами `<!-- CALIBRATION:START -->` / `<!-- CALIBRATION:END -->`
лежит вывод этого скрипта, а `tests/test_readme_numbers.py` перегоняет его
заново и падает, если содержимое README разошлось с фактом.

Запуск:
    .venv/bin/python -m scripts.measure_separation           # напечатать
    .venv/bin/python -m scripts.measure_separation --write   # вписать в README
"""

import argparse
from pathlib import Path

from rag.answer import MIN_SCORE, TOP_K
from rag.embeddings import TfidfEmbedder
from rag.ingest import load_documents
from rag.store import ChunkStore
from scripts.question_bank import OFF_TOPIC_QUESTIONS, RELEVANT_QUESTIONS

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"
README = Path(__file__).resolve().parent.parent / "README.md"

# Свип порога: показывает, что дело не в значении MIN_SCORE. Диапазон взят
# вокруг текущего порога, шире области, где вообще имеет смысл его двигать.
SWEEP = [0.08, 0.10, 0.12, 0.15, 0.20]

START_MARKER = "<!-- CALIBRATION:START -->"
END_MARKER = "<!-- CALIBRATION:END -->"


def _build_index():
    chunks = load_documents(SAMPLE_DOCS)
    embedder = TfidfEmbedder()
    texts = [c.text for c in chunks]
    embedder.fit(texts)
    vectors = embedder.encode(texts)
    store = ChunkStore(":memory:")
    store.add(chunks, vectors)
    return store, embedder


def _score(store, embedder, question: str) -> float:
    query_vec = embedder.encode([question])[0]
    results = store.search(query_vec, k=TOP_K)
    return results[0][1] if results else 0.0


def measure() -> dict:
    store, embedder = _build_index()

    off_topic = sorted(
        ((q, _score(store, embedder, q)) for q in OFF_TOPIC_QUESTIONS),
        key=lambda pair: pair[1],
        reverse=True,
    )
    relevant = sorted(
        ((q, _score(store, embedder, q)) for q in RELEVANT_QUESTIONS),
        key=lambda pair: pair[1],
    )

    false_positives = [(q, s) for q, s in off_topic if s >= MIN_SCORE]
    false_negatives = [(q, s) for q, s in relevant if s < MIN_SCORE]
    max_off_topic = off_topic[0][1] if off_topic else 0.0

    return {
        "min_score": MIN_SCORE,
        "off_topic_total": len(off_topic),
        "relevant_total": len(relevant),
        "max_off_topic_score": max_off_topic,
        "min_relevant_score": relevant[0][1] if relevant else 0.0,
        # насколько перекрываются диапазоны: сколько настоящих вопросов
        # набирает меньше, чем лучшая протечка. Это и есть предел, который
        # порогом не двигается — его видно только рядом с числом протечек
        "relevant_below_max_off_topic": sum(1 for _, s in relevant if s < max_off_topic),
        "sweep": [
            (
                thr,
                sum(1 for _, s in off_topic if s >= thr),
                sum(1 for _, s in relevant if s < thr),
            )
            for thr in SWEEP
        ],
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def render_markdown(data: dict) -> str:
    correct = (
        data["off_topic_total"]
        + data["relevant_total"]
        - len(data["false_positives"])
        - len(data["false_negatives"])
    )
    total = data["off_topic_total"] + data["relevant_total"]

    lines = [
        START_MARKER,
        "Контрольная выборка: `scripts/question_bank.py` —"
        f" офтопик {data['off_topic_total']},"
        f" реальных по `sample_docs/` {data['relevant_total']}."
        f" Порог `MIN_SCORE = {data['min_score']}`.",
        "",
        "| | Значение |",
        "|---|---|",
        f"| Классифицировано верно | {correct} из {total} |",
        f"| Офтопик выше порога (ложных срабатываний) |"
        f" {len(data['false_positives'])} из {data['off_topic_total']} |",
        f"| Реальных вопросов отклонено (ложных отказов) |"
        f" {len(data['false_negatives'])} из {data['relevant_total']} |",
        f"| Максимум скора офтопика | {data['max_off_topic_score']:.4f} |",
        f"| Минимум скора реального вопроса | {data['min_relevant_score']:.4f} |",
        f"| Реальных вопросов ниже максимума офтопика |"
        f" {data['relevant_below_max_off_topic']} из {data['relevant_total']} |",
        "",
    ]

    lines.append("Тот же прогон при других порогах — протечки и ложные отказы меняются"
                 " местами, полного разделения нет ни при одном:")
    lines.append("")
    lines.append("| `MIN_SCORE` | Протечек | Ложных отказов | Верно из "
                 f"{total} |")
    lines.append("|---|---|---|---|")
    for thr, fp, fn in data["sweep"]:
        mark = " (текущий)" if thr == data["min_score"] else ""
        lines.append(f"| {thr:.2f}{mark} | {fp} | {fn} | {total - fp - fn} |")
    lines.append("")

    if data["false_positives"]:
        lines.append("Офтопик-вопросы, прошедшие порог (лексически совпали с корпусом словами,"
                      " не смыслом — см. «Важно про поиск»):")
        lines.append("")
        for q, s in data["false_positives"]:
            lines.append(f"- `{s:.4f}` «{q}»")
        lines.append("")
    else:
        lines.append("Ни один офтопик-вопрос порог не прошёл.")
        lines.append("")

    if data["false_negatives"]:
        lines.append("Реальные вопросы, отклонённые вместо ответа:")
        lines.append("")
        for q, s in data["false_negatives"]:
            lines.append(f"- `{s:.4f}` «{q}»")
        lines.append("")
    else:
        lines.append("Ни один реальный вопрос по корпусу не отклонён.")
        lines.append("")

    lines.append(END_MARKER)
    return "\n".join(lines)


def write_readme(block: str) -> bool:
    """Заменяет блок между маркерами в README. Возвращает True, если файл
    изменился. Ручной шаг «скопируй вывод в README» — единственное место,
    где число может разойтись с фактом, поэтому его здесь и нет."""
    text = README.read_text()
    start = text.index(START_MARKER)
    end = text.index(END_MARKER) + len(END_MARKER)
    updated = text[:start] + block + text[end:]
    if updated == text:
        return False
    README.write_text(updated)
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m scripts.measure_separation")
    parser.add_argument(
        "--write",
        action="store_true",
        help="вписать блок в README между маркерами вместо печати в stdout",
    )
    args = parser.parse_args(argv)

    block = render_markdown(measure())
    if not args.write:
        print(block)
        return
    if write_readme(block):
        print(f"README обновлён: {README}")
    else:
        print("README уже совпадает с измерением")


if __name__ == "__main__":
    main()
