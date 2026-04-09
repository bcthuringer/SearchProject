import pytest
from ingestion.chunker import fixed_chunker, sentence_chunker, semantic_chunker, chunk_document

SAMPLE_TEXT = """
Elasticsearch is a distributed, RESTful search and analytics engine. It centrally stores 
your data so you can search, index, and analyze data of all shapes and sizes. Elasticsearch 
is built on Apache Lucene and was first released in 2010. It is commonly used for log 
analytics, full-text search, security intelligence, and business analytics.

ELSER, the Elastic Learned Sparse EncodeR, is a retrieval model trained by Elastic. 
It enables semantic search using sparse vectors, where each dimension corresponds to a 
token in the vocabulary and the value represents the token's importance to the passage. 
Unlike dense embeddings, ELSER does not require a fixed-size vector space.

Hybrid search combines multiple retrieval strategies to improve overall result quality. 
By fusing BM25, sparse vector, and dense vector results using Reciprocal Rank Fusion, 
we can leverage the strengths of each method while mitigating their individual weaknesses.
"""

METADATA = {"source": "test.txt", "title": "Test Document"}


def test_fixed_chunker_produces_chunks():
    chunks = fixed_chunker(SAMPLE_TEXT, METADATA)
    assert len(chunks) > 0
    for c in chunks:
        assert len(c.content.split()) <= 512 + 10  # small tolerance


def test_fixed_chunker_chunk_ids_sequential():
    chunks = fixed_chunker(SAMPLE_TEXT, METADATA)
    ids = [c.chunk_id for c in chunks]
    assert ids == list(range(len(chunks)))


def test_fixed_chunker_chunk_total_correct():
    chunks = fixed_chunker(SAMPLE_TEXT, METADATA)
    for c in chunks:
        assert c.chunk_total == len(chunks)


def test_sentence_chunker_preserves_sentences():
    chunks = sentence_chunker(SAMPLE_TEXT, METADATA)
    assert len(chunks) > 0
    # Reconstructed text should contain most original words
    all_text = " ".join(c.content for c in chunks)
    assert "Elasticsearch" in all_text
    assert "ELSER" in all_text


def test_sentence_chunker_metadata_preserved():
    chunks = sentence_chunker(SAMPLE_TEXT, METADATA)
    for c in chunks:
        assert c.metadata["source"] == "test.txt"
        assert c.metadata["title"] == "Test Document"


def test_semantic_chunker_returns_chunks():
    chunks = semantic_chunker(SAMPLE_TEXT, METADATA)
    assert len(chunks) > 0


def test_chunk_document_routes_correctly(monkeypatch):
    from config import settings as s
    monkeypatch.setattr(s.settings, "chunking_strategy", "fixed")
    chunks_fixed = chunk_document(SAMPLE_TEXT, METADATA)
    assert len(chunks_fixed) > 0

    monkeypatch.setattr(s.settings, "chunking_strategy", "sentence")
    chunks_sentence = chunk_document(SAMPLE_TEXT, METADATA)
    assert len(chunks_sentence) > 0


def test_empty_text_returns_empty():
    chunks = sentence_chunker("", METADATA)
    assert chunks == []
