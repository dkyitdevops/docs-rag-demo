"""Разбиение текста документа на перекрывающиеся чанки для индексации."""

import re
from dataclasses import dataclass

_WS_RE = re.compile(r"\s")


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str  # имя файла
    page: int | None
    index: int


def _last_whitespace(text: str, start: int, end: int) -> int:
    last = -1
    for match in _WS_RE.finditer(text, start, end):
        last = match.start()
    return last


def split(text: str, *, size: int = 800, overlap: int = 120) -> list[str]:
    """Режет текст на куски не длиннее size символов с перекрытием overlap.

    Границы сдвигаются к ближайшему пробельному символу слева, чтобы не
    резать слово пополам. Если в окне между start и size пробелов нет
    (длинное слово без пробелов), кусок обрезается жёстко по size.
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
            boundary = _last_whitespace(text, start, end)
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
            boundary = _last_whitespace(text, start, next_start)
            next_start = boundary + 1 if boundary > start else next_start
        # если после выравнивания прогресса нет (overlap >= размера куска) — двигаемся вперёд
        start = next_start if next_start > start else end
    return chunks
