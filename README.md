# DocMind — AI-Powered Research Assistant

A production-grade RAG (Retrieval-Augmented Generation) chatbot using Elasticsearch's three-way hybrid search:
**BM25 + ELSER sparse embeddings + Dense vector kNN**, fused with Reciprocal Rank Fusion (RRF).

---

## Architecture

```
User Query
    │
    ├──► BM25 (keyword)          → match query
    ├──► ELSER (sparse)          → text_expansion query
    └──► Dense Vector (semantic) → knn query
              │
              ▼
        RRF Fusion (native ES 8.9+)
              │
              ▼
        Re-ranker (cross-encoder)
              │
              ▼
        LLM (Claude / GPT-4) → Final Answer
```

---

## Project Structure

```
SearchProject/
├── config/
│   └── settings.py              # All config and env vars
├── data/
│   └── sample_docs/             # Drop raw documents here
├── elastic/
│   ├── client.py                # ES client singleton
│   ├── index_manager.py         # Index creation, mapping, ILM
│   └── pipeline_manager.py      # Ingest pipeline setup (ELSER + dense)
├── ingestion/
│   ├── chunker.py               # Chunking strategies
│   ├── loader.py                # Document loaders (PDF, txt, web)
│   └── ingestor.py              # Orchestrates load → chunk → index
├── retrieval/
│   ├── hybrid_retriever.py      # Three-way RRF retrieval query
│   ├── reranker.py              # Cross-encoder re-ranking
│   └── query_builder.py        # Builds ES query DSL
├── rag/
│   ├── prompt_builder.py        # Builds LLM prompt from context chunks
│   └── answer_generator.py     # Calls LLM and streams response
├── evaluation/
│   ├── eval_runner.py           # RAGAS-style evaluation harness
│   └── metrics.py               # Faithfulness, relevance, correctness
├── app/
│   └── chatbot.py               # Main CLI/Streamlit chatbot interface
├── notebooks/
│   └── exploration.ipynb        # Index inspection, query experiments
├── tests/
│   ├── test_chunker.py
│   ├── test_retriever.py
│   └── test_rag.py
├── .env.example
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Fill in your ES host, API keys, and LLM credentials
```

### 3. Set up Elasticsearch index + pipeline
```bash
python -m elastic.index_manager
python -m elastic.pipeline_manager
```

### 4. Ingest documents
```bash
python -m ingestion.ingestor --source data/sample_docs/
```

### 5. Run the chatbot
```bash
python -m app.chatbot
# or for Streamlit UI:
streamlit run app/chatbot.py
```

---

## Key Features

| Feature | Detail |
|---|---|
| ELSER sparse embeddings | `.elser_model_2` via ES ingest pipeline |
| Dense vector search | `text-embedding-3-small` via OpenAI or local HuggingFace model |
| Hybrid RRF fusion | Native ES 8.9+ `retriever.rrf` |
| Cross-encoder re-ranking | `ms-marco-MiniLM-L-6-v2` |
| Chunking strategies | Fixed-size, sentence-boundary, semantic |
| Evaluation harness | Faithfulness, answer relevance, context precision |
| Streaming LLM responses | Token-by-token streaming to terminal/UI |
| Observability | Query logs written back to ES index |

---

## Requirements

- Elasticsearch 8.9+ with ML node (for ELSER)
- Python 3.10+
- OpenAI or Anthropic API key (for LLM)
- 4GB+ RAM on ES node for ELSER model
