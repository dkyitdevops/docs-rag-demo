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
документе словарь может быть десятками тысяч терминов, и плотная матрица
такого размера на каждый чанк утекает по памяти на ровном месте;
разрежённое представление занимает памяти ровно по числу уникальных слов
в каждом конкретном тексте.

Стемминг (snowballstemmer, чистый Python, офлайн) сворачивает падежные формы
одного слова («квартал»/«квартала»/«квартале») к общему стеблю — без него
поиск по русскому не работает в принципе: словарь корпуса содержит одну
случайную форму слова, а не все, и вопрос почти никогда не использует ровно
ту же форму, что документ.
"""

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from importlib.metadata import version

import numpy as np
import snowballstemmer

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_stemmer = snowballstemmer.stemmer("russian")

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


# Фильтр идёт по стеблям, а не по словоформам: список выше — именительный
# падеж, и косвенная форма («каких» от «какой») мимо него проходит. В запросе
# такое слово оказывается отсутствующим в словаре корпуса, то есть получает
# максимальный idf в штрафе за незнакомые слова — нулевая информативность
# весит больше всего остального в вопросе.
_STOPWORD_STEMS = frozenset(_stemmer.stemWords(sorted(_STOPWORDS)))

# Отпечаток токенизации. Словарь в state() состоит из того, что вернул
# _tokenize; поменялись правила — старый индекс с новым запросом несовместим,
# хотя класс эмбеддера тот же самый и проверка embedder_kind это пропускает.
# Отпечаток считается из того, что на токенизацию влияет, а не вписан руками:
# иначе правка _STOPWORDS оставляет его прежним, и три настоящих вопроса молча
# превращаются в отказ. Тело самого _tokenize сюда не входит — правку его
# логики (порог длины слова, регистр) по-прежнему приходится помнить.
TOKENIZER_ID = "ru-snowball-v2-" + hashlib.blake2b(
    "\x00".join(
        [_TOKEN_RE.pattern, version("snowballstemmer"), *sorted(_STOPWORD_STEMS)]
    ).encode(),
    digest_size=6,
).hexdigest()


def _tokenize(text: str) -> list[str]:
    words = [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1]
    return [s for s in _stemmer.stemWords(words) if s not in _STOPWORD_STEMS]


class IncompatibleIndexError(Exception):
    """Сохранённое состояние собрано несовместимой версией эмбеддера."""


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

    def _oov_idf(self) -> float:
        # незнакомое слово по определению не встречается в корпусе ни разу —
        # это MAX редкость, а не отсутствие сигнала. Используется только
        # для нормы вектора запроса (см. encode) — под него нет измерения,
        # он никогда не попадает ни в один чанк.
        return float(self.idf.max()) + 1.0 if self.idf.size else 1.0

    def encode(self, texts: list[str]) -> list[dict[int, float]]:
        oov_idf = self._oov_idf()
        vectors: list[dict[int, float]] = []
        for text in texts:
            counts = Counter(_tokenize(text))
            total = sum(counts.values())
            if total == 0:
                vectors.append({})
                continue

            known = [(self.vocabulary[t], c) for t, c in counts.items() if t in self.vocabulary]
            oov_count = sum(c for t, c in counts.items() if t not in self.vocabulary)

            indices = np.array([i for i, _ in known], dtype=np.int64)
            raw = np.array([c for _, c in known], dtype=np.float64)
            tf = raw / total
            weighted = tf * self.idf[indices] if indices.size else np.zeros(0)

            # незнакомые слова не совпадают ни с одним чанком (для них нет
            # измерения), но обязаны увеличивать норму запроса — иначе вопрос
            # про другую сущность («Газпром», «США») теряет только часть,
            # которая всё равно ни с чем не пересекается, и оценивается так,
            # будто неизвестной части вообще не было
            oov_weight = (oov_count / total) * oov_idf if oov_count else 0.0

            norm = math.sqrt(float(np.dot(weighted, weighted)) + oov_weight * oov_weight)
            if norm > 0:
                weighted = weighted / norm
            vectors.append(dict(zip(indices.tolist(), weighted.tolist(), strict=True)))
        return vectors

    def state(self) -> dict:
        return {
            "tokenizer": TOKENIZER_ID,
            "vocabulary": self.vocabulary,
            "idf": self.idf.tolist(),
        }

    def load_state(self, data: dict) -> None:
        stored = data.get("tokenizer", "без отпечатка")
        if stored != TOKENIZER_ID:
            raise IncompatibleIndexError(
                f"индекс собран другой токенизацией ({stored}), а сейчас "
                f"{TOKENIZER_ID} — запустите ingest заново"
            )
        self.vocabulary = data["vocabulary"]
        self.idf = np.array(data["idf"], dtype=np.float64)
