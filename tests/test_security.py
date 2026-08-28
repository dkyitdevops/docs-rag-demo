import os

import pytest

from rag import ingest as ingest_module
from rag.ingest import IngestError, _resolve_within_root, load_documents


def test_dotdot_path_escaping_root_is_rejected(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    escaping = root / ".." / "outside.md"

    with pytest.raises(IngestError):
        _resolve_within_root(root, escaping)


def test_symlink_escaping_root_is_rejected_and_file_is_not_read(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.md"
    secret.write_text("СЕКРЕТНЫЕ ДАННЫЕ")

    link = root / "link.md"
    os.symlink(secret, link)

    calls = []
    original_reader = ingest_module._READERS[".md"]

    def counting_reader(path, max_bytes):
        calls.append(path)
        return original_reader(path, max_bytes)

    monkeypatch.setitem(ingest_module._READERS, ".md", counting_reader)

    with pytest.raises(IngestError):
        load_documents(root)

    assert calls == []  # проверка пути отбивает раньше, чем реализация читателя вызвана
