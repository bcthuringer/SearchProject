import logging
from dataclasses import dataclass
from elastic.client import get_client
from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    content: str
    score: float
    metadata: dict
    retrieval_scores: dict  # individual BM25 / ELSER / dense scores for analysis


def build_rrf_query(query_text: str, top_k: int) -> dict:
    """
    Three-way hybrid retrieval using Elasticsearch's native RRF combiner.
    Requires ES 8.9+ with the retriever API.

    Combines:
      1. BM25 (standard match query)
      2. ELSER sparse vector (text_expansion)
      3. Dense vector kNN (query_vector_builder)
    """
    return {
        "retriever": {
            "rrf": {
                "retrievers": [
                    # Leg 1: BM25 keyword search
                    {
                        "standard": {
                            "query": {
                                "match": {
                                    "content": {
                                        "query": query_text,
                                        "analyzer": "english"
                                    }
                                }
                            }
                        }
                    },
                    # Leg 2: ELSER sparse vector search
                    {
                        "standard": {
                            "query": {
                                "text_expansion": {
                                    "elser_embedding": {
                                        "model_id": settings.elser_model_id,
                                        "model_text": query_text
                                    }
                                }
                            }
                        }
                    },
                    # Leg 3: Dense vector kNN search
                    {
                        "knn": {
                            "field": "dense_embedding",
                            "num_candidates": settings.rrf_rank_window_size,
                            "k": top_k,
                            "query_vector_builder": {
                                "text_embedding": {
                                    "model_id": settings.dense_model_id,
                                    "model_text": query_text
                                }
                            }
                        }
                    }
                ],
                "rank_window_size": settings.rrf_rank_window_size,
                "rank_constant": settings.rrf_rank_constant
            }
        },
        "size": top_k,
        "_source": ["content", "metadata"],
    }


def build_filtered_query(query_text: str, top_k: int, filters: dict) -> dict:
    """
    RRF query with metadata pre-filtering.
    filters example: {"metadata.source": "arxiv", "metadata.date": {"gte": "2024-01-01"}}
    """
    must_filters = [{"term": {k: v}} if isinstance(v, str)
                    else {"range": {k: v}} for k, v in filters.items()]

    query = build_rrf_query(query_text, top_k)

    # Wrap each retriever leg with a bool filter
    for retriever in query["retriever"]["rrf"]["retrievers"]:
        if "standard" in retriever:
            original_query = retriever["standard"]["query"]
            retriever["standard"]["query"] = {
                "bool": {
                    "must": original_query,
                    "filter": must_filters
                }
            }
    return query


def retrieve(
    query_text: str,
    top_k: int | None = None,
    filters: dict | None = None
) -> list[RetrievedChunk]:
    """
    Execute hybrid RRF retrieval and return ranked chunks.

    Args:
        query_text: Natural language query
        top_k: Number of results (defaults to settings.retrieval_top_k)
        filters: Optional metadata filters dict

    Returns:
        List of RetrievedChunk ordered by RRF score descending
    """
    k = top_k or settings.retrieval_top_k
    es = get_client()

    query = (build_filtered_query(query_text, k, filters)
             if filters else build_rrf_query(query_text, k))

    response = es.search(index=settings.es_index_name, body=query)
    hits = response["hits"]["hits"]

    chunks = []
    for hit in hits:
        src = hit["_source"]
        chunks.append(RetrievedChunk(
            content=src.get("content", ""),
            score=hit["_score"],
            metadata=src.get("metadata", {}),
            retrieval_scores=hit.get("_explanation", {}),
        ))

    logger.info(f"Retrieved {len(chunks)} chunks for query: '{query_text[:60]}...'")
    return chunks
