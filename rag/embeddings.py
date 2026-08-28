"""Векторизация текста для поиска.

TfidfEmbedder — лексический поиск (совпадение слов, взвешенное по редкости),
а не семантические вектора: он не понимает синонимов и смысла, только буквы.
Реализация ниже нужна, чтобы демо работало полностью офлайн и без ключей.
Протокол Embedder позволяет заменить её на векторного провайдера (OpenAI,
Voyage, локальную модель) одной правкой в cli.py — остальной код (store,
answer) с эмбеддером работает только через fit/encode и не знает, что за
ними стоит.
"""

import math
import re
from collections import Counter
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(Protocol):
    def fit(self, corpus: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """tf-idf на numpy: без сети, без внешних моделей."""

    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)

    def fit(self, corpus: list[str]) -> None:
        doc_freq: Counter[str] = Counter()
        for doc in corpus:
            for token in set(_tokenize(doc)):
                doc_freq[token] += 1

        terms = sorted(doc_freq)
        self.vocabulary = {term: i for i, term in enumerate(terms)}
        n_docs = len(corpus)
        # сглаженный idf (как в scikit-learn): +1 не даёт делению на ноль
        # и не обнуляет вес слова, встретившегося во всех документах
        self.idf = np.array(
            [math.log((n_docs + 1) / (doc_freq[t] + 1)) + 1 for t in terms],
            dtype=np.float64,
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        dim = len(self.vocabulary)
        matrix = np.zeros((len(texts), dim), dtype=np.float64)
        for row, text in enumerate(texts):
            counts = Counter(_tokenize(text))
            for token, count in counts.items():
                col = self.vocabulary.get(token)
                if col is not None:
                    matrix[row, col] = count

        totals = matrix.sum(axis=1, keepdims=True)
        tf = matrix / np.where(totals == 0, 1, totals)
        weighted = tf * self.idf
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        normed = weighted / np.where(norms == 0, 1, norms)
        return normed.astype(np.float32)

    def to_dict(self) -> dict:
        """Сериализация состояния — нужна, чтобы `ask` в новом процессе
        использовал тот же словарь, что был построен на `ingest`."""
        return {"vocabulary": self.vocabulary, "idf": self.idf.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "TfidfEmbedder":
        embedder = cls()
        embedder.vocabulary = data["vocabulary"]
        embedder.idf = np.array(data["idf"], dtype=np.float64)
        return embedder
