"""Загрузка документов из каталога: чтение md/docx/pdf, лимиты, защита пути."""

from pathlib import Path

import docx
from pypdf import PdfReader

from rag.chunk import Chunk, split

SUPPORTED_SUFFIXES = {".md", ".docx", ".pdf"}


class IngestError(Exception):
    pass


def _resolve_within_root(root: Path, path: Path) -> Path:
    """Резолвит путь (разворачивая симлинки и ..) и проверяет, что результат
    не выходит за пределы root. Вызывается до открытия файла — если проверка
    не пройдена, чтения не происходит вообще."""
    resolved_root = root.resolve()
    resolved = path.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError:
        raise IngestError(f"путь выходит за пределы разрешённого каталога: {path}") from None
    return resolved


def _read_md(path: Path) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    return [
        Chunk(text=piece, source=path.name, page=None, index=i)
        for i, piece in enumerate(split(text))
    ]


def _read_docx(path: Path) -> list[Chunk]:
    document = docx.Document(str(path))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    return [
        Chunk(text=piece, source=path.name, page=None, index=i)
        for i, piece in enumerate(split(text))
    ]


def _read_pdf(path: Path) -> list[Chunk]:
    reader = PdfReader(str(path))
    chunks = []
    index = 0
    for page_number, page in enumerate(reader.pages, start=1):
        for piece in split(page.extract_text() or ""):
            chunks.append(Chunk(text=piece, source=path.name, page=page_number, index=index))
            index += 1
    return chunks


_READERS = {".md": _read_md, ".docx": _read_docx, ".pdf": _read_pdf}


def load_documents(
    root: Path, *, max_bytes: int = 10_000_000, max_files: int = 200
) -> list[Chunk]:
    root = Path(root)
    if not root.is_dir():
        raise IngestError(f"{root} не является каталогом")

    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in SUPPORTED_SUFFIXES)
    if len(paths) > max_files:
        raise IngestError(f"слишком много файлов: {len(paths)} > {max_files}")

    chunks: list[Chunk] = []
    for path in paths:
        resolved = _resolve_within_root(root, path)
        size = resolved.stat().st_size
        if size > max_bytes:
            raise IngestError(f"файл {path.name} превышает лимит {max_bytes} байт")
        chunks.extend(_READERS[path.suffix](resolved))
    return chunks
