import pytest
from unittest.mock import MagicMock, patch
from retrieval.hybrid_retriever import RetrievedChunk
from rag.prompt_builder import build_prompt, SYSTEM_PROMPT
from rag.answer_generator import generate_answer


def make_chunk(content: str, source: str = "test.pdf", score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        content=content,
        score=score,
        metadata={"source": source, "title": source},
        retrieval_scores={},
    )


# ── Prompt builder tests ──────────────────────────────────────────────────────

def test_build_prompt_returns_messages_list():
    chunks = [make_chunk("Elasticsearch is a search engine.")]
    messages = build_prompt("What is Elasticsearch?", chunks)
    assert isinstance(messages, list)
    assert len(messages) == 1
    assert messages[0]["role"] == "user"


def test_build_prompt_includes_query():
    chunks = [make_chunk("Some context.")]
    messages = build_prompt("What is ELSER?", chunks)
    assert "What is ELSER?" in messages[0]["content"]


def test_build_prompt_includes_chunk_content():
    chunks = [make_chunk("ELSER is a sparse retrieval model.")]
    messages = build_prompt("Tell me about ELSER", chunks)
    assert "ELSER is a sparse retrieval model." in messages[0]["content"]


def test_build_prompt_includes_source():
    chunks = [make_chunk("Dense vectors are used in kNN search.", source="my_paper.pdf")]
    messages = build_prompt("What are dense vectors?", chunks)
    assert "my_paper.pdf" in messages[0]["content"]


def test_build_prompt_multiple_chunks_numbered():
    chunks = [
        make_chunk("First passage.", source="doc1.pdf"),
        make_chunk("Second passage.", source="doc2.pdf"),
    ]
    messages = build_prompt("A question?", chunks)
    content = messages[0]["content"]
    assert "[1]" in content
    assert "[2]" in content


def test_system_prompt_is_string():
    assert isinstance(SYSTEM_PROMPT, str)
    assert len(SYSTEM_PROMPT) > 20


# ── Answer generator tests ────────────────────────────────────────────────────

def test_generate_answer_anthropic_non_stream(monkeypatch):
    from config import settings as s
    monkeypatch.setattr(s.settings, "llm_provider", "anthropic")

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="ELSER stands for Elastic Learned Sparse EncodeR.")]
    mock_client.messages.create.return_value = mock_response

    with patch("rag.answer_generator.anthropic.Anthropic", return_value=mock_client):
        chunks = [make_chunk("ELSER is a retrieval model.")]
        answer = generate_answer("What is ELSER?", chunks, stream=False)

    assert "ELSER" in answer
    mock_client.messages.create.assert_called_once()


def test_generate_answer_raises_on_unknown_provider(monkeypatch):
    from config import settings as s
    monkeypatch.setattr(s.settings, "llm_provider", "unknown_provider")
    chunks = [make_chunk("Some context.")]
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        generate_answer("Any question?", chunks, stream=False)


def test_generate_answer_stream_returns_generator(monkeypatch):
    from config import settings as s
    monkeypatch.setattr(s.settings, "llm_provider", "anthropic")

    mock_client = MagicMock()
    mock_stream = MagicMock()
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=False)
    mock_stream.text_stream = iter(["Hello", " world"])
    mock_client.messages.stream.return_value = mock_stream

    with patch("rag.answer_generator.anthropic.Anthropic", return_value=mock_client):
        chunks = [make_chunk("Some context.")]
        gen = generate_answer("A question?", chunks, stream=True)

    import types
    assert isinstance(gen, types.GeneratorType)
