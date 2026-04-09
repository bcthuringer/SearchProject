import logging
from elastic.client import get_client
from config.settings import settings

logger = logging.getLogger(__name__)


def build_pipeline_definition() -> dict:
    """
    Ingest pipeline with two inference processors:
      1. ELSER sparse embeddings (runs inside ES, no external call)
      2. Dense embeddings (via ES-hosted model or external)
    """
    return {
        "description": "DocMind pipeline: ELSER sparse + dense vector embeddings",
        "processors": [
            # Processor 1: ELSER sparse embeddings
            {
                "inference": {
                    "model_id": settings.elser_model_id,
                    "input_output": [
                        {
                            "input_field": "content",
                            "output_field": "elser_embedding"
                        }
                    ],
                    "on_failure": [
                        {
                            "append": {
                                "field": "_source._errors",
                                "value": "ELSER inference failed: {{ _ingest.on_failure_message }}"
                            }
                        }
                    ]
                }
            },
            # Processor 2: Dense vector embeddings
            # Replace model_id with your deployed dense model in ES
            # e.g., a HuggingFace model deployed via eland
            {
                "inference": {
                    "model_id": settings.dense_model_id,
                    "input_output": [
                        {
                            "input_field": "content",
                            "output_field": "dense_embedding"
                        }
                    ],
                    "on_failure": [
                        {
                            "append": {
                                "field": "_source._errors",
                                "value": "Dense inference failed: {{ _ingest.on_failure_message }}"
                            }
                        }
                    ]
                }
            },
            # Processor 3: Set indexed_at timestamp
            {
                "set": {
                    "field": "indexed_at",
                    "value": "{{_ingest.timestamp}}"
                }
            }
        ]
    }


def create_pipeline(recreate: bool = False) -> None:
    es = get_client()
    pipeline_id = settings.es_pipeline_name

    existing = es.ingest.get_pipeline(id=pipeline_id, ignore=[404])
    if existing and not recreate:
        logger.info(f"Pipeline '{pipeline_id}' already exists. Skipping.")
        return

    es.ingest.put_pipeline(id=pipeline_id, body=build_pipeline_definition())
    logger.info(f"Ingest pipeline '{pipeline_id}' created successfully.")


def deploy_elser_model() -> None:
    """
    Deploys the ELSER model if not already started.
    Requires an ML node in your ES cluster.
    """
    es = get_client()
    model_id = settings.elser_model_id

    try:
        status = es.ml.get_trained_models_stats(model_id=model_id)
        deployment = status["trained_model_stats"][0].get("deployment_stats", {})
        state = deployment.get("state", "unknown")
        logger.info(f"ELSER model '{model_id}' state: {state}")
    except Exception:
        logger.info(f"ELSER model '{model_id}' not yet deployed. Starting...")
        es.ml.start_trained_model_deployment(
            model_id=model_id,
            number_of_allocations=1,
            threads_per_allocation=1,
            wait_for="started"
        )
        logger.info(f"ELSER model '{model_id}' deployed.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    deploy_elser_model()
    create_pipeline(recreate=False)
