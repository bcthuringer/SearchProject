import logging
import sys
from retrieval.hybrid_retriever import retrieve
from retrieval.reranker import rerank
from rag.answer_generator import generate_answer
from config.settings import settings

logger = logging.getLogger(__name__)


def run_query(query: str, stream: bool = True) -> str:
    """Full RAG pipeline: retrieve → rerank → generate."""
    # Step 1: Hybrid RRF retrieval (BM25 + ELSER + dense kNN)
    chunks = retrieve(query, top_k=settings.retrieval_top_k)

    if not chunks:
        return "I couldn't find any relevant documents for your question."

    # Step 2: Cross-encoder re-ranking
    top_chunks = rerank(query, chunks, top_n=settings.reranker_top_n)

    # Step 3: LLM answer generation
    if stream:
        answer_parts = []
        for token in generate_answer(query, top_chunks, stream=True):
            print(token, end="", flush=True)
            answer_parts.append(token)
        print()  # newline after streaming
        return "".join(answer_parts)
    else:
        answer = generate_answer(query, top_chunks, stream=False)
        return answer


def cli():
    """Interactive CLI chatbot loop."""
    logging.basicConfig(level=logging.WARNING)
    print("\n🔍 DocMind — AI Research Assistant")
    print("   Hybrid search: BM25 + ELSER sparse + Dense kNN")
    print("   Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        print("\nDocMind: ", end="", flush=True)
        run_query(query, stream=True)
        print()


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def streamlit_app():
    import streamlit as st

    st.set_page_config(page_title="DocMind", page_icon="🔍", layout="wide")
    st.title("🔍 DocMind — AI Research Assistant")
    st.caption("Hybrid BM25 + ELSER sparse + Dense kNN search with RAG")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            chunks = retrieve(prompt, top_k=settings.retrieval_top_k)
            top_chunks = rerank(prompt, chunks, top_n=settings.reranker_top_n)

            with st.expander(f"📄 {len(top_chunks)} source chunks retrieved"):
                for i, chunk in enumerate(top_chunks, 1):
                    src = chunk.metadata.get("source", "unknown")
                    st.markdown(f"**[{i}] {src}** (score: {chunk.score:.4f})")
                    st.text(chunk.content[:300] + "...")

            answer_gen = generate_answer(prompt, top_chunks, stream=True)
            full_answer = st.write_stream(answer_gen)

        st.session_state.messages.append({"role": "assistant", "content": full_answer})


if __name__ == "__main__":
    if "--streamlit" in sys.argv or any("streamlit" in a for a in sys.argv):
        streamlit_app()
    else:
        cli()
