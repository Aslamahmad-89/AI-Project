
import pytest

from src.rag import vector_store


# 1. Workspace validation tests

def test_validate_workspace_valid_id():

    result = vector_store.validate_workspace("user_123")

    assert result == "user_123"


def test_validate_workspace_removes_extra_spaces():

    result = vector_store.validate_workspace("  user_123  ")

    assert result == "user_123"


@pytest.mark.parametrize(
    "workspace_id",
    ["", "   ", None, 123]
)
def test_validate_workspace_invalid_id(workspace_id):

    with pytest.raises(ValueError):
        vector_store.validate_workspace(workspace_id)


# 2. Document storage tests

def test_store_document_chunks_empty_list():

    result = vector_store.store_document_chunks(
        [],
        "policy.pdf",
        workspace_id="user_1"
    )

    assert result == 0


def test_store_document_chunks_success(monkeypatch):

    class FakeCollection:

        def __init__(self):
            self.deleted = None
            self.stored = None

        def delete(self, **kwargs):
            self.deleted = kwargs

        def upsert(self, **kwargs):
            self.stored = kwargs

    fake_collection = FakeCollection()

    monkeypatch.setattr(
        vector_store,
        "get_collection",
        lambda: fake_collection
    )

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: [[0.1, 0.2] for _ in texts]
    )

    chunks = [
        "Company provides health insurance.",
        "Employees receive paid leave."
    ]

    result = vector_store.store_document_chunks(
        chunks,
        "policy.pdf",
        workspace_id="user_1"
    )

    assert result == 2
    assert fake_collection.stored is not None
    assert fake_collection.stored["documents"] == chunks

    metadata = fake_collection.stored["metadatas"]

    assert len(metadata) == 2
    assert all(
        item["workspace_id"] == "user_1"
        for item in metadata
    )

    assert fake_collection.deleted["where"]["$and"] == [
        {"workspace_id": "user_1"},
        {"source": "policy.pdf"}
    ]


# 3. Document search tests

def test_search_documents_empty_workspace(monkeypatch):

    class FakeCollection:

        def get(self, **kwargs):
            return {"ids": [], "metadatas": []}

    monkeypatch.setattr(
        vector_store,
        "get_collection",
        lambda: FakeCollection()
    )

    def unexpected_embedding_call(texts):
        raise AssertionError(
            "Embedding should not run for an empty workspace."
        )

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        unexpected_embedding_call
    )

    result = vector_store.search_documents(
        "What is the leave policy?",
        workspace_id="user_1"
    )

    assert result == []


def test_search_documents_success(monkeypatch):

    class FakeCollection:

        def __init__(self):
            self.query_arguments = None

        def get(self, **kwargs):
            return {
                "ids": ["doc_1", "doc_2"]
            }

        def query(self, **kwargs):
            self.query_arguments = kwargs

            return {
                "documents": [
                    ["Health insurance is provided."]
                ],
                "metadatas": [
                    [{
                        "source": "policy.pdf",
                        "chunk_index": 0
                    }]
                ],
                "distances": [[0.15]]
            }

    fake_collection = FakeCollection()

    monkeypatch.setattr(
        vector_store,
        "get_collection",
        lambda: fake_collection
    )

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: [[0.1, 0.2]]
    )

    result = vector_store.search_documents(
        "What is the insurance policy?",
        top_k=3,
        workspace_id="user_1"
    )

    assert len(result) == 1
    assert result[0]["source"] == "policy.pdf"
    assert result[0]["chunk_index"] == 0
    assert result[0]["content"] == "Health insurance is provided."

    assert fake_collection.query_arguments["where"] == {
        "workspace_id": "user_1"
    }

    assert fake_collection.query_arguments["n_results"] == 2


# 4. Document source listing tests

def test_list_document_sources(monkeypatch):

    class FakeCollection:

        def get(self, **kwargs):
            return {
                "metadatas": [
                    {"source": "policy.pdf"},
                    {"source": "report.pdf"},
                    {"source": "policy.pdf"}
                ]
            }

    monkeypatch.setattr(
        vector_store,
        "get_collection",
        lambda: FakeCollection()
    )

    result = vector_store.list_document_sources(
        workspace_id="user_1"
    )

    assert result == ["policy.pdf", "report.pdf"]


# 5. Document deletion tests

def test_delete_document_success(monkeypatch):

    class FakeCollection:

        def __init__(self):
            self.deleted_ids = None

        def get(self, **kwargs):
            return {
                "ids": ["doc_1", "doc_2"]
            }

        def delete(self, **kwargs):
            self.deleted_ids = kwargs["ids"]

    fake_collection = FakeCollection()

    monkeypatch.setattr(
        vector_store,
        "get_collection",
        lambda: fake_collection
    )

    result = vector_store.delete_document(
        "policy.pdf",
        workspace_id="user_1"
    )

    assert result == 2
    assert fake_collection.deleted_ids == ["doc_1", "doc_2"]


def test_delete_document_not_found(monkeypatch):

    class FakeCollection:

        def get(self, **kwargs):
            return {"ids": []}

        def delete(self, **kwargs):
            raise AssertionError(
                "Delete should not run when no documents exist."
            )

    monkeypatch.setattr(
        vector_store,
        "get_collection",
        lambda: FakeCollection()
    )

    result = vector_store.delete_document(
        "missing.pdf",
        workspace_id="user_1"
    )

    assert result == 0
