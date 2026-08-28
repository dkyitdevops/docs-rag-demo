"""Загрузка документов из каталога: чтение md/docx/pdf, лимиты, защита пути."""

import logging
import zipfile
from pathlib import Path

import docx
from pypdf import PdfReader

from rag.chunk import Chunk, split

SUPPORTED_SUFFIXES = {".md", ".docx", ".pdf"}
MAX_PDF_PAGES = 500

logger = logging.getLogger(__name__)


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


def _read_md(path: Path, max_bytes: int) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    return [
        Chunk(text=piece, source=path.name, page=None, index=i)
        for i, piece in enumerate(split(text))
    ]


def _read_docx(path: Path, max_bytes: int) -> list[Chunk]:
    # docx — это zip: маленький архив может развернуться в огромный XML
    # (zip-бомба). Считаем распакованный размер до того, как python-docx
    # вообще начнёт его парсить.
    with zipfile.ZipFile(path) as archive:
        total = sum(info.file_size for info in archive.infolist())
    if total > max_bytes:
        raise IngestError(
            f"файл {path.name} разворачивается в {total} байт — больше лимита {max_bytes}"
        )

    document = docx.Document(str(path))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    return [
        Chunk(text=piece, source=path.name, page=None, index=i)
        for i, piece in enumerate(split(text))
    ]


def _read_pdf(path: Path, max_bytes: int) -> list[Chunk]:
    reader = PdfReader(str(path))
    if len(reader.pages) > MAX_PDF_PAGES:
        raise IngestError(f"файл {path.name}: {len(reader.pages)} страниц > лимита {MAX_PDF_PAGES}")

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

    all_files = [p for p in root.rglob("*") if p.is_file()]
    paths = sorted(p for p in all_files if p.suffix.lower() in SUPPORTED_SUFFIXES)
    for skipped in sorted(set(all_files) - set(paths)):
        logger.info("пропущен файл без поддерживаемого расширения: %s", skipped.name)

    if len(paths) > max_files:
        raise IngestError(f"слишком много файлов: {len(paths)} > {max_files}")

    chunks: list[Chunk] = []
    for path in paths:
        resolved = _resolve_within_root(root, path)
        size = resolved.stat().st_size
        if size > max_bytes:
            raise IngestError(f"файл {path.name} превышает лимит {max_bytes} байт")
        reader = _READERS[path.suffix.lower()]
        try:
            chunks.extend(reader(resolved, max_bytes))
        except IngestError:
            raise
        except Exception as e:
            # битый md (не utf-8), битый pdf/docx (повреждённый архив/поток) —
            # любая ошибка парсинга становится IngestError, а не падением наружу.
            # Полный traceback уходит в лог — иначе баг в самом ридере
            # неотличим от честно битого файла заказчика.
            logger.exception("ошибка чтения %s", path.name)
            raise IngestError(f"не удалось прочитать {path.name}: {e}") from e
    return chunks
