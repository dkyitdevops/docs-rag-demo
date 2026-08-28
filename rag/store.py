"""Хранилище чанков и их векторов в sqlite: переживает переоткрытие процесса.

Вектора — разрежённые (dict[индекс термина, вес]), см. rag/embeddings.py.
Хранятся как JSON в текстовой колонке; поиск — скалярное произведение по
пересечению ключей запроса и чанка, без обхода полного словаря корпуса.
"""

import json
import sqlite3
from pathlib import Path

from rag.chunk import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    page INTEGER,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    vector TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def looks_like_chunk_store(path: Path) -> bool:
    """Проверка перед перезаписью существующего файла под --store.

    Открывает файл в режиме только для чтения (mode=ro) — если это не sqlite
    или чужая база без таблицы chunks, вернёт False и ничего не создаст и не
    изменит в файле, даже случайно. Путь идёт через Path.as_uri(), а не
    конкатенацией строки — иначе спецсимволы в имени файла (например, `?`)
    ломают разбор sqlite URI.
    """
    try:
        uri = f"{Path(path).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    except (sqlite3.Error, ValueError):
        return False
    try:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'"
        ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False
    finally:
        conn.close()


class ChunkStore:
    def __init__(self, path: Path) -> None:
        self._conn = sqlite3.connect(path)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def add(
        self, chunks: list[Chunk], vectors: list[dict[int, float]], *, dim: int | None = None
    ) -> None:
        self._check_dim(dim)
        rows = [
            (chunk.source, chunk.page, chunk.index, chunk.text, json.dumps(vector))
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._conn.executemany(
            "INSERT INTO chunks (source, page, chunk_index, text, vector) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        self._conn.commit()
        if dim is not None:
            self.set_meta("dim", str(dim))

    def search(
        self,
        query_vec: dict[int, float],
        k: int = 5,
        *,
        dim: int | None = None,
        min_shared_terms: int = 0,
    ) -> list[tuple[Chunk, float]]:
        """min_shared_terms — сколько различных терминов запроса должны
        совпасть с чанком, чтобы он вообще попал в результаты. Одно редкое
        совпавшее слово — слабое доказательство релевантности (см. answer.py);
        по умолчанию 0 — фильтр не применяется, ChunkStore сам по себе не
        диктует политику отказа."""
        self._check_dim(dim)
        query_sql = "SELECT source, page, chunk_index, text, vector FROM chunks"
        rows = self._conn.execute(query_sql).fetchall()
        if not rows:
            return []

        scored = []
        for source, page, chunk_index, text, vector_json in rows:
            vector = json.loads(vector_json)
            shared = sum(1 for term in query_vec if str(term) in vector)
            if shared < min_shared_terms:
                continue
            score = sum(w * vector.get(str(term), 0.0) for term, w in query_vec.items())
            scored.append((Chunk(text=text, source=source, page=page, index=chunk_index), score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]

    def _check_dim(self, dim: int | None) -> None:
        if dim is None:
            return
        stored = self.get_meta("dim")
        if stored is not None and int(stored) != dim:
            raise ValueError(
                f"хранилище построено эмбеддером размерности {stored}, "
                f"а сейчас передана размерность {dim} — вектора несовместимы"
            )

    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
        self._conn.commit()

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def __len__(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def close(self) -> None:
        self._conn.close()
