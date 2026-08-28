import pytest

from rag.embeddings import Embedder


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
