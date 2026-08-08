from weather_embeddings import chunk_text


def test_short_text_is_single_chunk():
    assert chunk_text("hello weather", chunk_size=800, overlap=100) == ["hello weather"]


def test_overlap_chunking():
    text = "x" * 1700
    chunks = chunk_text(text, chunk_size=800, overlap=100)
    assert len(chunks) == 3
    assert len(chunks[0]) == 800
    assert len(chunks[1]) == 800
    assert len(chunks[2]) == 300
