import logging
import argparse
from datetime import datetime, timezone
from elasticsearch.helpers import bulk
from elastic.client import get_client
from ingestion.loader import load_source, load_directory
from ingestion.chunker import chunk_document
from config.settings import settings

logger = logging.getLogger(__name__)


def chunk_to_doc(chunk) -> dict:
    """Convert a Chunk object into an ES document."""
    return {
        "_index": settings.es_index_name,
        "_source": {
            "content": chunk.content,
            "metadata": chunk.metadata | {
                "chunk_id": chunk.chunk_id,
                "chunk_total": chunk.chunk_total,
            },
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        },
        "pipeline": settings.es_pipeline_name,  # triggers ELSER + dense embedding
    }


def ingest_source(source: str, batch_size: int = 50) -> int:
    """Load, chunk, and index a single source (file or URL)."""
    doc = load_source(source)
    chunks = chunk_document(doc.content, doc.metadata)
    logger.info(f"'{source}' → {len(chunks)} chunks "
                f"(strategy: {settings.chunking_strategy})")

    es = get_client()
    actions = [chunk_to_doc(c) for c in chunks]

    success, errors = bulk(
        es,
        actions,
        chunk_size=batch_size,
        request_timeout=120,
        raise_on_error=False,
    )
    if errors:
        logger.error(f"{len(errors)} indexing errors for '{source}'")
        for err in errors[:3]:
            logger.error(err)
    logger.info(f"Indexed {success}/{len(chunks)} chunks from '{source}'")
    return success


def ingest_directory(directory: str, batch_size: int = 50) -> int:
    """Ingest all documents from a directory."""
    docs = load_directory(directory)
    total = 0
    for doc in docs:
        try:
            total += ingest_source(doc.metadata["source"], batch_size)
        except Exception as e:
            logger.error(f"Failed to ingest {doc.metadata['source']}: {e}")
    logger.info(f"Total chunks indexed: {total}")
    return total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Ingest documents into DocMind")
    parser.add_argument("--source", required=True,
                        help="Path to file, directory, or URL")
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args()

    import os
    if os.path.isdir(args.source):
        ingest_directory(args.source, args.batch_size)
    else:
        ingest_source(args.source, args.batch_size)
