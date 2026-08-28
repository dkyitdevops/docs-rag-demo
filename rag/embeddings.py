"""Векторизация текста для поиска.

TfidfEmbedder — лексический поиск (совпадение слов, взвешенное по редкости),
а не семантические вектора: он не понимает синонимов и смысла, только буквы.
Реализация ниже нужна, чтобы демо работало полностью офлайн и без ключей.
Embedder — абстрактный базовый класс, единственная точка контракта: fit/encode
обязательны (нет реализации — класс не инстанцируется, TypeError на месте
объявления, а не тихий None или AttributeError при первом вызове), state/
load_state — персистентность между процессами (ingest пишет в ChunkStore,
ask читает оттуда же) с пустой реализацией по умолчанию, унаследованной
любым подклассом.
Заменить TfidfEmbedder на векторного провайдера (OpenAI, Voyage, локальную
модель) — одна правка: rag/cli.py:make_embedder(). Остальной код (store,
answer) работает с эмбеддером только через этот класс.

encode() возвращает разрежённое представление — список словарей
{индекс_термина: вес} — а не плотную матрицу (тексты × словарь). На большом
документе размер словаря может быть десятками тысяч терминов, и плотная
матрица такого размера на каждый чанк утекает по памяти на ровном месте;
разрежённое представление занимает памяти ровно по числу уникальных слов
в каждом конкретном тексте.
"""

import math
import re
from abc import ABC, abstractmethod
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Служебные слова и местоимения без различительной силы для поиска: без
# фильтра они всё равно попадают в словарь с idf почти как у редкого слова
# (сглаживание +1 не даёт весу упасть до нуля даже для слова, встречающегося
# в каждом документе), и один такой предлог в вопросе может набрать скор
# выше MIN_SCORE на документе, где он просто часто встречается.
_STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "её", "мне", "было", "вот", "от", "меня",
    "еще", "ещё", "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну",
    "вдруг", "ли", "если", "уже", "или", "быть", "был", "него", "до", "вас",
    "нибудь", "опять", "уж", "вам", "сказал", "ведь", "там", "потом", "себя",
    "ничего", "ей", "может", "они", "тут", "где", "есть", "надо", "ней",
    "для", "мы", "тебя", "их", "чем", "была", "сам", "чтоб", "без", "будто",
    "чего", "раз", "тоже", "себе", "под", "будет", "ж", "тогда", "кто",
    "этот", "того", "потому", "этого", "какой", "какая", "какое", "какие",
    "совсем", "ним", "здесь", "этом", "один", "почти", "мой", "тем", "чтобы",
    "кажется", "сейчас", "были", "куда", "зачем", "всех",
    "никогда", "можно", "при", "об", "это", "эти", "эта", "этой",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class Embedder(ABC):
    @abstractmethod
    def fit(self, corpus: list[str]) -> None: ...

    @abstractmethod
    def encode(self, texts: list[str]) -> list[dict[int, float]]: ...

    def state(self) -> dict:
        """Состояние для сохранения в ChunkStore между процессами."""
        return {}

    def load_state(self, data: dict) -> None:  # noqa: B027 — пустая реализация нужна как есть
        """Восстановление состояния, сохранённого state()."""


class TfidfEmbedder(Embedder):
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

    def encode(self, texts: list[str]) -> list[dict[int, float]]:
        vectors: list[dict[int, float]] = []
        for text in texts:
            counts = Counter(_tokenize(text))
            pairs = [(self.vocabulary[t], c) for t, c in counts.items() if t in self.vocabulary]
            if not pairs:
                vectors.append({})
                continue

            indices = np.array([i for i, _ in pairs], dtype=np.int64)
            raw = np.array([c for _, c in pairs], dtype=np.float64)
            tf = raw / raw.sum()
            weighted = tf * self.idf[indices]
            norm = np.linalg.norm(weighted)
            if norm > 0:
                weighted = weighted / norm
            vectors.append(dict(zip(indices.tolist(), weighted.tolist(), strict=True)))
        return vectors

    def state(self) -> dict:
        return {"vocabulary": self.vocabulary, "idf": self.idf.tolist()}

    def load_state(self, data: dict) -> None:
        self.vocabulary = data["vocabulary"]
        self.idf = np.array(data["idf"], dtype=np.float64)
