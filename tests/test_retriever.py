"""Tests for Chroma vector retrieval without network calls."""

from app.ingestion import MockEmbedder
from app.retrieval import ChromaRetriever, UserContext


class FakeCollection:
    def __init__(self, metadata=None) -> None:
        self.query_arguments = {}
        self.metadata = metadata or {
            "doc_status": "active",
            "fault_code": "P0335",
            "access_roles": "technician, service_advisor",
        }

    def query(self, **kwargs):
        self.query_arguments = kwargs
        return {
            "ids": [["FC-NOV-P0335-001::chunk-0001"]],
            "documents": [["Fault code P0335 diagnosis and resolution."]],
            "metadatas": [[self.metadata]],
            "distances": [[0.125]],
        }


def test_retriever_embeds_query_applies_filters_and_parses_results() -> None:
    collection = FakeCollection()
    retriever = ChromaRetriever(MockEmbedder(dimensions=8), ".", collection=collection)
    user = UserContext("user-1", "technician", "US", "dealer-1")

    results = retriever.retrieve("My Vela is showing P0335.", user, top_k=3)

    assert len(results) == 1
    assert results[0].chunk_id == "FC-NOV-P0335-001::chunk-0001"
    assert results[0].distance == 0.125
    assert collection.query_arguments["n_results"] == 12
    assert len(collection.query_arguments["query_embeddings"][0]) == 8
    assert collection.query_arguments["where"] == {"doc_status": {"$eq": "active"}}
    assert retriever.last_diagnostics.raw_retrieved_count == 1
    assert retriever.last_diagnostics.role_filtered_count == 1
    assert retriever.last_diagnostics.final_context_count == 1


def test_retriever_builds_unauthorized_role_filter() -> None:
    collection = FakeCollection()
    retriever = ChromaRetriever(MockEmbedder(), ".", collection=collection)

    retriever.retrieve(
        "Powertrain warranty",
        UserContext("guest-1", "guest", "US", "public"),
    )

    assert collection.query_arguments["where"] == {"doc_status": {"$eq": "active"}}
    assert retriever.last_diagnostics.role_filtered_count == 0


def test_retriever_can_rerank_and_include_outdated_candidates() -> None:
    collection = FakeCollection(
        metadata={
            "doc_status": "outdated",
            "access_roles": "warranty_admin",
        }
    )
    retriever = ChromaRetriever(MockEmbedder(), ".", collection=collection)

    results = retriever.retrieve(
        "Powertrain warranty",
        UserContext("user-1", "warranty_admin", "US", "dealer-1"),
        top_k=2,
        rerank=True,
        include_outdated=True,
    )

    assert "where" not in collection.query_arguments
    assert collection.query_arguments["n_results"] == 8
    assert results[0].final_score is not None


def test_retriever_allows_missing_access_roles_as_poc_behavior() -> None:
    collection = FakeCollection(metadata={"doc_status": "active"})
    retriever = ChromaRetriever(MockEmbedder(), ".", collection=collection)

    results = retriever.retrieve(
        "Powertrain warranty",
        UserContext("guest-1", "guest", "US", "public"),
    )

    assert len(results) == 1
    assert retriever.last_diagnostics.role_filtered_count == 1
