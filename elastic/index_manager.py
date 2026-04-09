import logging
from elastic.client import get_client
from config.settings import settings

logger = logging.getLogger(__name__)

INDEX_MAPPING = {
    "mappings": {
        "properties": {
            # Raw document content (for BM25)
            "content": {
                "type": "text",
                "analyzer": "english"
            },
            # ELSER sparse vector field
            "elser_embedding": {
                "type": "sparse_vector"
            },
            # Dense vector field for semantic kNN search
            "dense_embedding": {
                "type": "dense_vector",
                "dims": settings.dense_vector_dims,
                "index": True,
                "similarity": "cosine"
            },
            # Document metadata
            "metadata": {
                "properties": {
                    "source":     {"type": "keyword"},
                    "title":      {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                    "chunk_id":   {"type": "integer"},
                    "chunk_total":{"type": "integer"},
                    "date":       {"type": "date"},
                    "author":     {"type": "keyword"},
                    "section":    {"type": "keyword"},
                    "page":       {"type": "integer"},
                }
            },
            # Timestamps
            "indexed_at": {"type": "date"},
        }
    },
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "analysis": {
            "analyzer": {
                "english": {
                    "type": "standard",
                    "stopwords": "_english_"
                }
            }
        }
    }
}

ILM_POLICY = {
    "policy": {
        "phases": {
            "hot":    {"actions": {"rollover": {"max_size": "10gb", "max_age": "30d"}}},
            "warm":   {"min_age": "30d", "actions": {"shrink": {"number_of_shards": 1}}},
            "delete": {"min_age": "365d", "actions": {"delete": {}}}
        }
    }
}


def create_index(recreate: bool = False) -> None:
    es = get_client()
    index = settings.es_index_name

    if es.indices.exists(index=index):
        if recreate:
            logger.warning(f"Deleting existing index: {index}")
            es.indices.delete(index=index)
        else:
            logger.info(f"Index '{index}' already exists. Skipping creation.")
            return

    es.indices.create(index=index, body=INDEX_MAPPING)
    logger.info(f"Created index '{index}' with sparse + dense vector mapping.")


def setup_ilm_policy(policy_name: str = "docmind-ilm") -> None:
    es = get_client()
    es.ilm.put_lifecycle(name=policy_name, policy=ILM_POLICY["policy"])
    logger.info(f"ILM policy '{policy_name}' applied.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_index(recreate=False)
    setup_ilm_policy()
