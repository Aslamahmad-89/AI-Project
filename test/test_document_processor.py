
from src.rag.document_processor import split_into_chunks


def test_split_into_chunks_returns_list():
    text = "This is a sample business document. " * 100

    chunks = split_into_chunks(
        text,
        chunk_size=800,
        overlap=120
    )

    assert isinstance(chunks, list)
    assert len(chunks) > 0


def test_split_into_chunks_preserves_content():
    text = "Business intelligence helps organizations make decisions."

    chunks = split_into_chunks(
        text,
        chunk_size=800,
        overlap=120
    )

    combined_text = " ".join(chunks)

    assert "Business intelligence" in combined_text
    assert "make decisions" in combined_text


def test_split_into_chunks_respects_chunk_size():
    text = "Business data analysis. " * 200

    chunks = split_into_chunks(
        text,
        chunk_size=800,
        overlap=120
    )

    assert all(len(chunk) <= 800 for chunk in chunks)
