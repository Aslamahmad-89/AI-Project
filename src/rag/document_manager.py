
from src.rag.document_processor import (
    extract_text,
    split_into_chunks,
    validate_uploaded_file
)

from src.rag.vector_store import store_document_chunks


def process_uploaded_document(uploaded_file):

    filename = uploaded_file.name

    # Extract document text
    validate_uploaded_file(uploaded_file)

    text = extract_text(uploaded_file)

    if not text.strip():
        raise ValueError(
            f"No readable text found in {filename}. "
            "Scanned PDFs may require OCR."
        )

    # Split text into chunks
    chunks = split_into_chunks(
        text,
        chunk_size=800,
        overlap=120
    )

    if not chunks:
        raise ValueError("No text chunks could be created.")

    # Store embeddings in ChromaDB
    stored_count = store_document_chunks(
        chunks,
        filename
    )

    return {
        "filename": filename,
        "chunks": stored_count,
        "status": "success"
    }
