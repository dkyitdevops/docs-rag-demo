"""Разбиение текста документа на перекрывающиеся чанки для индексации."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str  # имя файла
    page: int | None
    index: int


def split(text: str, *, size: int = 800, overlap: int = 120) -> list[str]:
    """Режет текст на куски не длиннее size символов с перекрытием overlap.

    Границы всегда сдвигаются к ближайшему пробелу слева, чтобы не резать
    слово пополам — за это отвечает rfind(" ", ...) ниже.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = end - overlap
        if next_start > start:
            # сдвигаем начало следующего куска на границу слова, иначе overlap
            # может начаться с середины слова, обрезанного с другой стороны
            boundary = text.rfind(" ", start, next_start)
            next_start = boundary + 1 if boundary > start else next_start
        # если после выравнивания прогресса нет (overlap >= размера куска) — двигаемся вперёд
        start = next_start if next_start > start else end
    return chunks
