"""Tests for Chroma vector retrieval without network calls."""

from app.ingestion import MockEmbedder
from app.retrieval import ChromaRetriever, UserContext


class FakeCollection:
    def __init__(self) -> None:
        self.query_arguments = {}

    def query(self, **kwargs):
        self.query_arguments = kwargs
        return {
            "ids": [["FC-NOV-P0335-001::chunk-0001"]],
            "documents": [["Fault code P0335 diagnosis and resolution."]],
            "metadatas": [[{"doc_status": "active", "fault_code": "P0335"}]],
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
    assert collection.query_arguments["n_results"] == 3
    assert len(collection.query_arguments["query_embeddings"][0]) == 8
    conditions = collection.query_arguments["where"]["$and"]
    assert {"role_technician": {"$eq": True}} in conditions
    assert {"region": {"$in": ["US", "GLOBAL"]}} in conditions
    assert {"doc_status": {"$eq": "active"}} in conditions
    assert {"model": {"$eq": "Vela"}} in conditions
    assert {"fault_code": {"$eq": "P0335"}} in conditions
    assert {"chunk_type": {"$in": ["fault_code"]}} in conditions


def test_retriever_builds_unauthorized_role_filter() -> None:
    collection = FakeCollection()
    retriever = ChromaRetriever(MockEmbedder(), ".", collection=collection)

    retriever.retrieve(
        "Powertrain warranty",
        UserContext("guest-1", "guest", "US", "public"),
    )

    assert {"role_guest": {"$eq": True}} in collection.query_arguments["where"]["$and"]


def test_retriever_can_rerank_and_include_outdated_candidates() -> None:
    collection = FakeCollection()
    retriever = ChromaRetriever(MockEmbedder(), ".", collection=collection)

    results = retriever.retrieve(
        "Powertrain warranty",
        UserContext("user-1", "warranty_admin", "US", "dealer-1"),
        top_k=2,
        rerank=True,
        include_outdated=True,
    )

    conditions = collection.query_arguments["where"]["$and"]
    assert {"doc_status": {"$eq": "active"}} not in conditions
    assert collection.query_arguments["n_results"] == 6
    assert results[0].final_score is not None
