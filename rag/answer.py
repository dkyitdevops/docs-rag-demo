"""Сборка ответа: поиск чанков, отказ при низком скоре, обращение к модели."""

from dataclasses import dataclass, field
from typing import Protocol

from rag.chunk import Chunk
from rag.embeddings import Embedder
from rag.store import ChunkStore

MIN_SCORE = 0.12
MIN_SHARED_TERMS = 2  # см. rag/store.py:search — одно совпавшее слово не считается совпадением
TOP_K = 4

_REFUSAL_TEXT = "В загруженных документах нет уверенного совпадения по этому вопросу."


class LLM(Protocol):
    def complete(self, question: str, context: str) -> str: ...


@dataclass
class Answer:
    text: str
    citations: list[Chunk] = field(default_factory=list)
    refused: bool = False


def _format_context(chunks: list[Chunk]) -> str:
    parts = []
    for chunk in chunks:
        label = f"{chunk.source}, стр. {chunk.page}" if chunk.page else chunk.source
        parts.append(f"[{label}]\n{chunk.text}")
    return "\n\n".join(parts)


def _format_search_only(chunks: list[Chunk]) -> str:
    lines = ["Режим поиска без модели (нет ANTHROPIC_API_KEY). Похожие фрагменты:"]
    for chunk in chunks:
        label = f"{chunk.source}, стр. {chunk.page}" if chunk.page else chunk.source
        lines.append(f"— [{label}] {chunk.text}")
    return "\n".join(lines)


def answer(question: str, store: ChunkStore, embedder: Embedder, llm: LLM | None) -> Answer:
    query_vec = embedder.encode([question])[0]
    results = store.search(query_vec, k=TOP_K, min_shared_terms=MIN_SHARED_TERMS)

    if not results or results[0][1] < MIN_SCORE:
        # ниже порога — модель вообще не зовём, чтобы не получить уверенно
        # звучащий, но выдуманный ответ на вопрос не по корпусу
        return Answer(text=_REFUSAL_TEXT, citations=[], refused=True)

    # TOP_K результатов может включать чанки с нулевым или низким скором —
    # они не совпали с вопросом ни одним словом, просто заполнили k слотов.
    # В контекст модели и в цитаты идёт только то, что реально прошло порог.
    top_chunks = [chunk for chunk, score in results if score >= MIN_SCORE]

    if llm is None:
        return Answer(text=_format_search_only(top_chunks), citations=top_chunks, refused=False)

    text = llm.complete(question, _format_context(top_chunks))
    return Answer(text=text, citations=top_chunks, refused=False)
