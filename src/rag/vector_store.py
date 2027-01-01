import hashlib

import chromadb
import ollama


EMBEDDING_MODEL = "nomic-embed-text"
DATABASE_PATH = "chroma_db"
COLLECTION_NAME = "business_documents"


def get_collection():

    client = chromadb.PersistentClient(
        path=DATABASE_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def validate_workspace(workspace_id):

    if not isinstance(workspace_id, str) or not workspace_id.strip():
        raise ValueError("A valid workspace ID is required.")

    return workspace_id.strip()


def generate_embeddings(texts):

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=texts
    )

    return response.embeddings


def store_document_chunks(
    chunks,
    source_name,
    workspace_id="default"
):

    workspace_id = validate_workspace(workspace_id)

    if not chunks:
        return 0

    collection = get_collection()

    # Remove old chunks of this document in this workspace.
    collection.delete(
        where={
            "$and": [
                {"workspace_id": workspace_id},
                {"source": source_name}
            ]
        }
    )

    embeddings = generate_embeddings(chunks)

    ids = []
    metadatas = []

    for index, chunk in enumerate(chunks):

        unique_text = (
            f"{workspace_id}_{source_name}_{index}_{chunk}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

        metadatas.append({
            "workspace_id": workspace_id,
            "source": source_name,
            "chunk_index": index
        })

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


def search_documents(
    question,
    top_k=3,
    workspace_id="default"
):

    workspace_id = validate_workspace(workspace_id)

    collection = get_collection()

    workspace_records = collection.get(
        where={"workspace_id": workspace_id},
        include=["metadatas"]
    )

    workspace_count = len(workspace_records.get("ids", []))

    if workspace_count == 0:
        return []

    query_embedding = generate_embeddings(
        [question]
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, workspace_count),
        where={"workspace_id": workspace_id}
    )

    retrieved_documents = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):

        retrieved_documents.append({
            "content": document,
            "source": metadata.get("source", "Unknown"),
            "chunk_index": metadata.get("chunk_index", -1),
            "distance": distance
        })

    return retrieved_documents


def list_document_sources(workspace_id="default"):

    workspace_id = validate_workspace(workspace_id)

    collection = get_collection()

    results = collection.get(
        where={"workspace_id": workspace_id},
        include=["metadatas"]
    )

    sources = set()

    for metadata in results.get("metadatas", []):

        if metadata and metadata.get("source"):
            sources.add(metadata["source"])

    return sorted(sources)


def delete_document(
    source_name,
    workspace_id="default"
):

    workspace_id = validate_workspace(workspace_id)

    collection = get_collection()

    results = collection.get(
        where={
            "$and": [
                {"workspace_id": workspace_id},
                {"source": source_name}
            ]
        },
        include=["metadatas"]
    )

    document_ids = results.get("ids", [])

    if not document_ids:
        return 0

    collection.delete(ids=document_ids)

    return len(document_ids)