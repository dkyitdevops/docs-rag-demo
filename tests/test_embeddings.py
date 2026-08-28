import pytest

from rag.embeddings import Embedder, _tokenize


def test_incomplete_embedder_subclass_cannot_be_instantiated():
    """Embedder — ABC, а не структурный Protocol: подкласс без encode() не
    должен инстанцироваться вообще (TypeError на месте создания объекта),
    а не проваливаться позже AttributeError при первом вызове. Откат ABC
    обратно в Protocol проходит остальные 65+ тестов молча — этот тест
    ловит именно регрессию этого класса."""

    class Incomplete(Embedder):
        def fit(self, corpus: list[str]) -> None:
            pass
        # encode() не переопределён — обязателен по @abstractmethod

    with pytest.raises(TypeError):
        Incomplete()


@pytest.mark.parametrize("word", ["каких", "какими", "этими", "теми", "чему"])
def test_inflected_stopword_is_filtered_out(word):
    """Стоп-слова фильтруются после стемминга. Иначе косвенная форма
    («каких» от «какой») мимо списка полных словоформ попадает в токены, и
    для запроса она — слово, которого нет в корпусе, то есть максимальный
    idf в штрафе за незнакомые слова: нулевая информативность даёт
    наибольший вес."""
    assert _tokenize(word) == []
