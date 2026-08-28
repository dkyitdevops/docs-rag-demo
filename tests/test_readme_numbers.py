"""Числа в разделе README «Что может пойти не так» не редактируются руками —
их печатает scripts/measure_separation.py. Этот тест перегоняет скрипт
заново и падает, если содержимое между маркерами разошлось с README:
разошлось — значит кто-то поправил число руками либо забыл перегенерировать
после правки scripts/question_bank.py."""

from pathlib import Path

from scripts.measure_separation import END_MARKER, START_MARKER, measure, render_markdown

README = Path(__file__).resolve().parent.parent / "README.md"


def test_readme_calibration_block_matches_live_measurement():
    readme_text = README.read_text()
    start = readme_text.index(START_MARKER)
    end = readme_text.index(END_MARKER) + len(END_MARKER)
    embedded = readme_text[start:end]

    expected = render_markdown(measure())

    assert embedded == expected, (
        "README «Что может пойти не так» разошёлся с выводом "
        "scripts/measure_separation.py — перегенерируй блок между "
        f"{START_MARKER} и {END_MARKER} и вставь в README, а не правь числа руками"
    )
