import logging
from retrieval.hybrid_retriever import RetrievedChunk
from config.settings import settings

logger = logging.getLogger(__name__)

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.info("Cross-encoder re-ranker loaded.")
    return _reranker


def rerank(query: str, chunks: list[RetrievedChunk],
           top_n: int | None = None) -> list[RetrievedChunk]:
    """
    Re-score retrieved chunks using a cross-encoder model.
    Cross-encoders jointly encode (query, passage) — more accurate than
    bi-encoder similarity but too slow for full corpus search.
    Used as a second-stage ranker over the RRF top-k results.
    """
    n = top_n or settings.reranker_top_n
    if not chunks:
        return chunks

    reranker = _get_reranker()
    pairs = [(query, chunk.content) for chunk in chunks]
    scores = reranker.predict(pairs, show_progress_bar=False)

    ranked = sorted(
        zip(chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    top = [chunk for chunk, _ in ranked[:n]]
    for chunk, score in ranked[:n]:
        chunk.retrieval_scores["reranker_score"] = float(score)

    logger.info(f"Re-ranked {len(chunks)} → top {n} chunks.")
    return top
