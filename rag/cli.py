"""CLI: `python -m rag ingest <каталог>` и `python -m rag ask "<вопрос>"`."""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from rag.answer import answer
from rag.embeddings import Embedder, TfidfEmbedder
from rag.ingest import IngestError, load_documents
from rag.llm import AnthropicLLM
from rag.store import ChunkStore, looks_like_chunk_store

load_dotenv()

DEFAULT_STORE = Path("rag_store.sqlite3")


def make_embedder() -> Embedder:
    """Единственная точка конструирования эмбеддера. Чтобы перейти на
    векторного провайдера — поменять только эту функцию, и ingest, и ask
    подхватят новую реализацию через протокол Embedder."""
    return TfidfEmbedder()


def _vector_dim(vectors: list[dict[int, float]]) -> int:
    indices = [i for vec in vectors for i in vec]
    return max(indices) + 1 if indices else 0


def _ingest(args: argparse.Namespace) -> int:
    try:
        chunks = load_documents(Path(args.root))
    except IngestError as e:
        print(f"Ошибка загрузки: {e}", file=sys.stderr)
        return 1

    if not chunks:
        print("В каталоге не найдено ни одного поддерживаемого документа (.md, .docx, .pdf)")
        return 1

    embedder = make_embedder()
    texts = [chunk.text for chunk in chunks]
    embedder.fit(texts)
    vectors = embedder.encode(texts)

    store_path = Path(args.store)
    if store_path.exists():
        if not looks_like_chunk_store(store_path):
            print(
                f"{store_path} уже существует и не похож на хранилище rag — не трогаю его",
                file=sys.stderr,
            )
            return 1
        store_path.unlink()
        print(f"Предыдущий индекс в {store_path} удалён, строю заново")

    store = ChunkStore(store_path)
    store.add(chunks, vectors, dim=_vector_dim(vectors))
    store.set_meta("embedder", json.dumps(embedder.state()))
    store.set_meta("embedder_kind", type(embedder).__qualname__)
    store.close()

    sources = {chunk.source for chunk in chunks}
    print(f"Загружено {len(sources)} документ(ов), {len(chunks)} чанк(ов) -> {store_path}")
    return 0


def _ask(args: argparse.Namespace) -> int:
    store_path = Path(args.store)
    if not store_path.exists():
        print(
            f"Хранилище {store_path} не найдено — сначала запустите `python -m rag ingest`",
            file=sys.stderr,
        )
        return 1

    store = ChunkStore(store_path)
    meta = store.get_meta("embedder")
    if meta is None:
        print(
            "Хранилище повреждено: нет состояния эмбеддера, запустите ingest заново",
            file=sys.stderr,
        )
        return 1
    embedder = make_embedder()
    stored_kind = store.get_meta("embedder_kind")
    actual_kind = type(embedder).__qualname__
    if stored_kind is not None and stored_kind != actual_kind:
        print(
            f"Индекс собран другим эмбеддером ({stored_kind}), а сейчас настроен "
            f"{actual_kind} — запустите ingest заново",
            file=sys.stderr,
        )
        return 1
    embedder.load_state(json.loads(meta))

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        llm = AnthropicLLM(api_key)
    else:
        llm = None
        print("ANTHROPIC_API_KEY не задан — режим поиска по цитатам без вызова модели")

    result = answer(args.question, store, embedder, llm)
    store.close()

    print(result.text)
    if not result.refused and result.citations:
        print("\nЦитаты:")
        for chunk in result.citations:
            label = f"{chunk.source}, стр. {chunk.page}" if chunk.page else chunk.source
            print(f"— {label}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="загрузить документы в хранилище")
    ingest_parser.add_argument("root", help="каталог с документами")
    ingest_parser.add_argument("--store", default=str(DEFAULT_STORE), help="путь к файлу хранилища")
    ingest_parser.set_defaults(func=_ingest)

    ask_parser = subparsers.add_parser("ask", help="задать вопрос по загруженным документам")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--store", default=str(DEFAULT_STORE), help="путь к файлу хранилища")
    ask_parser.set_defaults(func=_ask)

    args = parser.parse_args(argv)
    return args.func(args)
