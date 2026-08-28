"""Гарантия «смена эмбеддера — одна правка в make_embedder()»
проверяется прогоном настоящего CLI, а не голословно в README."""

from hashlib import blake2b
from pathlib import Path

from rag import cli
from rag.embeddings import Embedder, TfidfEmbedder

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


class HashingEmbedder(Embedder):
    """Минимальный «векторный провайдер»: без fit-состояния, не переопределяет
    state()/load_state() — обязаны сработать реализации по умолчанию из
    Embedder (ABC), унаследованные без явного вызова super().

    Хеширование через blake2b, а не встроенный hash() — hash() рандомизирован
    по PYTHONHASHSEED на процесс: в реальном CLI ingest и ask — два отдельных
    процесса, и с hash() индекс, построенный в одном, был бы несовместим сам
    с собой при чтении в другом. blake2b детерминирован между процессами,
    как и должен быть настоящий векторный провайдер."""

    DIM = 32

    def fit(self, corpus: list[str]) -> None:
        pass  # состояния нет — encode не зависит от корпуса

    def encode(self, texts: list[str]) -> list[dict[int, float]]:
        vectors = []
        for text in texts:
            vec: dict[int, float] = {}
            for token in text.lower().split():
                digest = blake2b(token.encode(), digest_size=4).digest()
                idx = int.from_bytes(digest, "big") % self.DIM
                vec[idx] = vec.get(idx, 0.0) + 1.0
            vectors.append(vec)
        return vectors


def test_swapped_embedder_works_through_real_ingest_and_ask(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "make_embedder", lambda: HashingEmbedder())
    store_path = tmp_path / "store.sqlite3"

    rc = cli.main(["ingest", str(SAMPLE_DOCS), "--store", str(store_path)])
    assert rc == 0
    capsys.readouterr()

    rc = cli.main(["ask", "Сколько дней составляет ежегодный отпуск?", "--store", str(store_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "hr_policy.docx" in out


def test_swapped_embedder_needs_its_own_min_score_calibration(tmp_path, monkeypatch, capsys):
    """MIN_SCORE=0.12 в rag/answer.py откалиброван на скорах TfidfEmbedder —
    это не универсальная константа. С «наивным» эмбеддером (счётчик слов без
    idf-взвешивания и без нормировки к диапазону TfidfEmbedder) отказ на
    офтопик-вопрос перестаёт срабатывать: refused=False, hash — и Answer
    возвращает все чанки корпуса как цитаты. Это ожидаемо и задокументировано
    (README «Что заменить на боевое»): подстановка реального векторного
    провайдера требует пересчитать MIN_SCORE под его диапазон скоров, а не
    только сменить make_embedder()."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "make_embedder", lambda: HashingEmbedder())
    store_path = tmp_path / "store.sqlite3"

    assert cli.main(["ingest", str(SAMPLE_DOCS), "--store", str(store_path)]) == 0
    capsys.readouterr()

    rc = cli.main(["ask", "Какая столица Австралии?", "--store", str(store_path)])
    assert rc == 0
    out = capsys.readouterr().out
    msg = "HashingEmbedder не откалиброван под MIN_SCORE — офтопик получает ответ, а не отказ"
    assert "Цитаты" in out, msg


def test_ask_refuses_when_store_was_built_with_a_different_embedder(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    store_path = tmp_path / "store.sqlite3"

    monkeypatch.setattr(cli, "make_embedder", lambda: HashingEmbedder())
    assert cli.main(["ingest", str(SAMPLE_DOCS), "--store", str(store_path)]) == 0

    monkeypatch.setattr(cli, "make_embedder", TfidfEmbedder)
    rc = cli.main(["ask", "Сколько дней составляет ежегодный отпуск?", "--store", str(store_path)])

    assert rc == 1
    assert "другим эмбеддером" in capsys.readouterr().err
