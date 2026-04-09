from pydantic_settings import BaseSettings
from typing import Literal


class Settings(BaseSettings):
    # Elasticsearch
    es_host: str = "https://localhost:9200"
    es_api_key: str = ""
    es_index_name: str = "docmind"
    es_pipeline_name: str = "docmind-pipeline"

    # ELSER
    elser_model_id: str = ".elser_model_2"

    # Dense embeddings
    dense_model_provider: Literal["openai", "huggingface"] = "openai"
    dense_model_id: str = "text-embedding-3-small"
    dense_vector_dims: int = 1536

    # LLM
    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    llm_model: str = "claude-sonnet-4-20250514"

    # Retrieval
    retrieval_top_k: int = 10
    rrf_rank_window_size: int = 50
    rrf_rank_constant: int = 20
    reranker_top_n: int = 5

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64
    chunking_strategy: Literal["fixed", "sentence", "semantic"] = "sentence"

    # Observability
    enable_query_logging: bool = True
    query_log_index: str = "docmind-query-logs"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
