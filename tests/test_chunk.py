from rag.chunk import split


def test_short_text_gives_single_chunk():
    text = "Короткий текст без нужды резать."
    assert split(text, size=800, overlap=120) == [text]


def test_long_text_splits_with_overlap_and_progress():
    words = [f"слово{i}" for i in range(400)]
    text = " ".join(words)

    chunks = split(text, size=200, overlap=40)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 200


def test_chunk_boundaries_do_not_break_words():
    words = [f"слово{i}" for i in range(400)]
    text = " ".join(words)

    chunks = split(text, size=200, overlap=40)

    for chunk in chunks:
        for token in chunk.split():
            assert token in words, f"обрезанное слово: {token!r}"


def test_consecutive_chunks_overlap():
    words = [f"слово{i}" for i in range(400)]
    text = " ".join(words)

    chunks = split(text, size=200, overlap=40)

    first_tokens = set(chunks[0].split())
    second_tokens = set(chunks[1].split())
    assert first_tokens & second_tokens
