from retrieval.hybrid_retriever import RetrievedChunk

SYSTEM_PROMPT = """You are DocMind, an expert research assistant. 
Answer the user's question using ONLY the context passages provided below.
If the context doesn't contain enough information, say so clearly — do not hallucinate.
Cite the source of your answer when possible (e.g. "According to [source]...").
Be concise and precise."""


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """
    Build the messages array for the LLM call.
    Returns in Anthropic/OpenAI compatible format.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.metadata.get("source", "unknown")
        title = chunk.metadata.get("title", "")
        label = title or source
        context_parts.append(f"[{i}] Source: {label}\n{chunk.content}")

    context_block = "\n\n---\n\n".join(context_parts)

    user_message = f"""Context passages:

{context_block}

---

Question: {query}

Answer:"""

    return [
        {"role": "user", "content": user_message}
    ]
