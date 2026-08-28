"""C1/N3/N4: гарантия «смена эмбеддера — одна правка в make_embedder()»
проверяется прогоном настоящего CLI, а не голословно в README."""

from pathlib import Path

from rag import cli
from rag.embeddings import Embedder, TfidfEmbedder

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


class HashingEmbedder(Embedder):
    """Минимальный «векторный провайдер»: без fit-состояния, не переопределяет
    state()/load_state() — обязаны сработать реализации по умолчанию из
    Embedder (ABC), унаследованные без явного вызова super()."""

    DIM = 32

    def fit(self, corpus: list[str]) -> None:
        pass  # состояния нет — encode не зависит от корпуса

    def encode(self, texts: list[str]) -> list[dict[int, float]]:
        vectors = []
        for text in texts:
            vec: dict[int, float] = {}
            for token in text.lower().split():
                idx = hash(token) % self.DIM
                vec[idx] = vec.get(idx, 0.0) + 1.0
            vectors.append(vec)
        return vectors


def test_swapped_embedder_works_through_real_ingest_and_ask(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "make_embedder", lambda: HashingEmbedder())
    store_path = tmp_path / "store.sqlite3"

    rc = cli.main(["ingest", str(SAMPLE_DOCS), "--store", str(store_path)])
    assert rc == 0

    rc = cli.main(["ask", "Сколько дней составляет ежегодный отпуск?", "--store", str(store_path)])
    assert rc == 0


def test_ask_refuses_when_store_was_built_with_a_different_embedder(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    store_path = tmp_path / "store.sqlite3"

    monkeypatch.setattr(cli, "make_embedder", lambda: HashingEmbedder())
    assert cli.main(["ingest", str(SAMPLE_DOCS), "--store", str(store_path)]) == 0

    monkeypatch.setattr(cli, "make_embedder", TfidfEmbedder)
    rc = cli.main(["ask", "Сколько дней составляет ежегодный отпуск?", "--store", str(store_path)])

    assert rc == 1
    assert "другим эмбеддером" in capsys.readouterr().err
