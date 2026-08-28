"""Гарантия «смена эмбеддера — одна правка в make_embedder()»
проверяется прогоном настоящего CLI, а не голословно в README."""

import json
import subprocess
import sys
from hashlib import blake2b
from pathlib import Path

import pytest

from rag import cli
from rag.embeddings import Embedder, TfidfEmbedder
from rag.store import ChunkStore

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
    офтопик-вопрос перестаёт срабатывать: refused=False, и в цитаты идут
    первые TOP_K чанков корпуса подряд. Это ожидаемо и задокументировано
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


def _rewrite_embedder_state(store_path: Path, mutate) -> None:
    store = ChunkStore(store_path)
    state = json.loads(store.get_meta("embedder"))
    mutate(state)
    store.set_meta("embedder", json.dumps(state))
    store.close()


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda s: s.pop("tokenizer"), id="без отпечатка токенизатора"),
        pytest.param(lambda s: s.update(tokenizer="ru-plain-v0"), id="чужой токенизатор"),
    ],
)
def test_ask_refuses_index_built_by_another_tokenizer(tmp_path, monkeypatch, capsys, mutate):
    """Индекс, собранный прошлой версией кода, отличается от текущего не
    классом эмбеддера, а токенизацией: словарь там из полных словоформ, а
    запрос теперь стеммится. Проверки embedder_kind на это не хватает —
    класс тот же самый, и без отпечатка токенизатора ask молча ищет по
    несовместимым векторам и отвечает «нет уверенного совпадения» с кодом 0,
    то есть выглядит как честный отказ."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    store_path = tmp_path / "store.sqlite3"
    assert cli.main(["ingest", str(SAMPLE_DOCS), "--store", str(store_path)]) == 0
    capsys.readouterr()

    _rewrite_embedder_state(store_path, mutate)

    rc = cli.main(["ask", "Сколько дней составляет ежегодный отпуск?", "--store", str(store_path)])

    assert rc == 1
    assert "ingest" in capsys.readouterr().err


_ENCODE_IN_SUBPROCESS = """
import json, sys
sys.path[:0] = [{repo!r}, {tests!r}]
import test_cli
print(json.dumps(test_cli.HashingEmbedder().encode([sys.argv[1]])[0]))
"""


def test_swapped_embedder_encodes_identically_in_another_process():
    """ingest и ask в настоящем CLI — два разных процесса, и подставленный
    эмбеддер обязан давать одни и те же индексы в обоих, иначе индекс
    несовместим сам с собой. Внутри одного процесса это выполняется и на
    встроенном hash(), рандомизированном по PYTHONHASHSEED, — поэтому
    проверка идёт вторым процессом, как в tests/test_logging.py."""
    repo = Path(__file__).resolve().parent.parent
    text = "ежегодный оплачиваемый отпуск"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _ENCODE_IN_SUBPROCESS.format(repo=str(repo), tests=str(repo / "tests")),
            text,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr

    here = {str(k): v for k, v in HashingEmbedder().encode([text])[0].items()}
    assert json.loads(result.stdout) == here
