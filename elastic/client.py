from elasticsearch import Elasticsearch
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

_client: Elasticsearch | None = None


def get_client() -> Elasticsearch:
    """Return a singleton Elasticsearch client."""
    global _client
    if _client is None:
        _client = Elasticsearch(
            hosts=[settings.es_host],
            api_key=settings.es_api_key,
            request_timeout=60,
            retry_on_timeout=True,
            max_retries=3,
        )
        info = _client.info()
        logger.info(f"Connected to Elasticsearch {info['version']['number']} "
                    f"at {settings.es_host}")
    return _client
