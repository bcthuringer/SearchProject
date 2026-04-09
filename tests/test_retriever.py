import pytest
from retrieval.hybrid_retriever import build_rrf_query, build_filtered_query


def test_rrf_query_structure():
    query = build_rrf_query("what is ELSER?", top_k=10)

    assert "retriever" in query
    assert "rrf" in query["retriever"]
    rrf = query["retriever"]["rrf"]

    assert "retrievers" in rrf
    assert len(rrf["retrievers"]) == 3
    assert rrf["rank_window_size"] > 0
    assert rrf["rank_constant"] > 0
    assert query["size"] == 10


def test_rrf_query_has_bm25_leg():
    query = build_rrf_query("test query", top_k=5)
    retrievers = query["retriever"]["rrf"]["retrievers"]
    bm25_legs = [r for r in retrievers if "standard" in r and
                 "match" in r["standard"].get("query", {})]
    assert len(bm25_legs) == 1


def test_rrf_query_has_elser_leg():
    query = build_rrf_query("test query", top_k=5)
    retrievers = query["retriever"]["rrf"]["retrievers"]
    elser_legs = [r for r in retrievers if "standard" in r and
                  "text_expansion" in r["standard"].get("query", {})]
    assert len(elser_legs) == 1


def test_rrf_query_has_knn_leg():
    query = build_rrf_query("test query", top_k=5)
    retrievers = query["retriever"]["rrf"]["retrievers"]
    knn_legs = [r for r in retrievers if "knn" in r]
    assert len(knn_legs) == 1


def test_filtered_query_adds_filters():
    filters = {"metadata.source": "arxiv"}
    query = build_filtered_query("neural networks", top_k=5, filters=filters)

    retrievers = query["retriever"]["rrf"]["retrievers"]
    for retriever in retrievers:
        if "standard" in retriever:
            q = retriever["standard"]["query"]
            assert "bool" in q
            assert "filter" in q["bool"]


def test_filtered_query_range_filter():
    filters = {"metadata.date": {"gte": "2024-01-01"}}
    query = build_filtered_query("deep learning", top_k=5, filters=filters)
    retrievers = query["retriever"]["rrf"]["retrievers"]

    for retriever in retrievers:
        if "standard" in retriever:
            filter_clauses = retriever["standard"]["query"]["bool"]["filter"]
            range_filters = [f for f in filter_clauses if "range" in f]
            assert len(range_filters) == 1


def test_query_size_respected():
    for k in [5, 10, 20]:
        query = build_rrf_query("test", top_k=k)
        assert query["size"] == k
