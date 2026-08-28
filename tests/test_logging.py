"""README обещает: битый файл даёт IngestError, а не падает трейсбеком
наружу. logger.exception() в rag/ingest.py без сконфигурированного хендлера
уходит в logging.lastResort и печатает трейсбек в stderr — ровно то, что
README обещает не делать. Воспроизводится только настоящим процессом:
pytest сам вешает хендлер на root-логгер для перехвата логов теста, и это
маскирует lastResort изнутри одного процесса. rag/__init__.py добавляет
NullHandler на логгер пакета — фикс проверяется тут через subprocess,
а не in-process."""

import subprocess
import sys
from pathlib import Path

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


def test_broken_file_ingest_does_not_leak_traceback_to_stderr(tmp_path):
    bad_dir = tmp_path / "docs"
    bad_dir.mkdir()
    (bad_dir / "bad.md").write_bytes("текст в cp1251".encode("cp1251"))
    store_path = tmp_path / "store.sqlite3"

    result = subprocess.run(
        [sys.executable, "-m", "rag", "ingest", str(bad_dir), "--store", str(store_path)],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert "Traceback" not in result.stderr, result.stderr
    assert "Ошибка загрузки" in result.stderr
