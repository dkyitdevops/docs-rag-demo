"""Хранилище чанков и их векторов в sqlite: переживает переоткрытие процесса."""

import sqlite3
from pathlib import Path

import numpy as np

from rag.chunk import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    page INTEGER,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class ChunkStore:
    def __init__(self, path: Path) -> None:
        self._conn = sqlite3.connect(path)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        rows = [
            (chunk.source, chunk.page, chunk.index, chunk.text, vector.astype(np.float32).tobytes())
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._conn.executemany(
            "INSERT INTO chunks (source, page, chunk_index, text, vector) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        self._conn.commit()

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        query_sql = "SELECT source, page, chunk_index, text, vector FROM chunks"
        rows = self._conn.execute(query_sql).fetchall()
        if not rows:
            return []

        query = query_vec.astype(np.float32)
        scored = []
        for source, page, chunk_index, text, vector_blob in rows:
            vector = np.frombuffer(vector_blob, dtype=np.float32)
            score = float(np.dot(query, vector))
            scored.append((Chunk(text=text, source=source, page=page, index=chunk_index), score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]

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
