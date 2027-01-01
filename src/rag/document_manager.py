from src.rag.document_processor import (
    extract_text,
    split_into_chunks,
    validate_uploaded_file
)

from src.rag.vector_store import (
    store_document_chunks,
    validate_workspace
)


def process_uploaded_document(
    uploaded_file,
    workspace_id="default"
):

    workspace_id = validate_workspace(workspace_id)

    filename = uploaded_file.name

    # Validate uploaded file
    validate_uploaded_file(uploaded_file)

    # Extract document text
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

    # Store chunks inside the specified workspace
    stored_count = store_document_chunks(
        chunks,
        filename,
        workspace_id=workspace_id
    )

    return {
        "filename": filename,
        "chunks": stored_count,
        "workspace_id": workspace_id,
        "status": "success"
    }