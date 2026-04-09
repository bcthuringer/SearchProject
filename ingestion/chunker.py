from dataclasses import dataclass
from typing import Generator
import nltk
from config.settings import settings

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


@dataclass
class Chunk:
    content: str
    chunk_id: int
    chunk_total: int   # filled in after all chunks are known
    metadata: dict


def fixed_chunker(text: str, metadata: dict) -> list[Chunk]:
    """Split text into fixed-size token windows with overlap."""
    words = text.split()
    size = settings.chunk_size
    overlap = settings.chunk_overlap
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + size, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append(Chunk(content=chunk_text, chunk_id=len(chunks),
                            chunk_total=0, metadata=metadata.copy()))
        if end == len(words):
            break
        start += size - overlap

    for c in chunks:
        c.chunk_total = len(chunks)
    return chunks


def sentence_chunker(text: str, metadata: dict) -> list[Chunk]:
    """
    Group sentences into chunks that stay under the token limit.
    Preserves sentence boundaries — better for Q&A retrieval quality.
    """
    sentences = nltk.sent_tokenize(text)
    chunks = []
    current_words: list[str] = []
    size = settings.chunk_size
    overlap_sents: list[str] = []

    for sent in sentences:
        sent_words = sent.split()
        if len(current_words) + len(sent_words) > size and current_words:
            chunk_text = " ".join(current_words)
            chunks.append(Chunk(content=chunk_text, chunk_id=len(chunks),
                                chunk_total=0, metadata=metadata.copy()))
            # carry over last few sentences for overlap
            overlap_sents = overlap_sents[-2:] + [sent]
            current_words = " ".join(overlap_sents).split()
        else:
            current_words.extend(sent_words)
            overlap_sents.append(sent)

    if current_words:
        chunks.append(Chunk(content=" ".join(current_words), chunk_id=len(chunks),
                            chunk_total=0, metadata=metadata.copy()))

    for c in chunks:
        c.chunk_total = len(chunks)
    return chunks


def semantic_chunker(text: str, metadata: dict) -> list[Chunk]:
    """
    Splits on semantic boundaries using cosine similarity between
    consecutive sentence embeddings. Falls back to sentence chunker
    if sentence-transformers is unavailable.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        model = SentenceTransformer("all-MiniLM-L6-v2")
        sentences = nltk.sent_tokenize(text)
        if len(sentences) < 3:
            return sentence_chunker(text, metadata)

        embeddings = model.encode(sentences, show_progress_bar=False)
        similarities = [
            float(np.dot(embeddings[i], embeddings[i + 1]) /
                  (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])))
            for i in range(len(embeddings) - 1)
        ]

        # Find split points where similarity drops (semantic boundaries)
        threshold = float(np.percentile(similarities, 25))
        split_indices = {i + 1 for i, sim in enumerate(similarities) if sim < threshold}

        chunks = []
        current: list[str] = []
        for i, sent in enumerate(sentences):
            if i in split_indices and current:
                chunks.append(Chunk(
                    content=" ".join(current), chunk_id=len(chunks),
                    chunk_total=0, metadata=metadata.copy()
                ))
                current = [sent]
            else:
                current.append(sent)

        if current:
            chunks.append(Chunk(content=" ".join(current), chunk_id=len(chunks),
                                chunk_total=0, metadata=metadata.copy()))

        for c in chunks:
            c.chunk_total = len(chunks)
        return chunks

    except ImportError:
        return sentence_chunker(text, metadata)


def chunk_document(text: str, metadata: dict) -> list[Chunk]:
    """Route to the configured chunking strategy."""
    strategy = settings.chunking_strategy
    if strategy == "fixed":
        return fixed_chunker(text, metadata)
    elif strategy == "semantic":
        return semantic_chunker(text, metadata)
    else:
        return sentence_chunker(text, metadata)
