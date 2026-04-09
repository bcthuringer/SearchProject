import logging
from typing import Generator
from retrieval.hybrid_retriever import RetrievedChunk
from rag.prompt_builder import build_prompt, SYSTEM_PROMPT
from config.settings import settings

logger = logging.getLogger(__name__)


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    stream: bool = True
) -> str | Generator[str, None, None]:
    """
    Generate an answer from retrieved context chunks.

    Args:
        query: The user's question
        chunks: Re-ranked context passages
        stream: If True, yields tokens as a generator

    Returns:
        Full answer string (stream=False) or token generator (stream=True)
    """
    messages = build_prompt(query, chunks)

    if settings.llm_provider == "anthropic":
        return _anthropic_generate(messages, stream)
    elif settings.llm_provider == "openai":
        return _openai_generate(messages, stream)
    else:
        raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


def _anthropic_generate(messages: list[dict], stream: bool):
    import anthropic
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    if stream:
        def _stream():
            with client.messages.stream(
                model=settings.llm_model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                messages=messages,
            ) as s:
                for text in s.text_stream:
                    yield text
        return _stream()
    else:
        response = client.messages.create(
            model=settings.llm_model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        return response.content[0].text


def _openai_generate(messages: list[dict], stream: bool):
    from openai import OpenAI
    client = OpenAI(api_key=settings.openai_api_key)

    all_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

    if stream:
        def _stream():
            response = client.chat.completions.create(
                model=settings.llm_model,
                messages=all_messages,
                max_tokens=1024,
                stream=True,
            )
            for chunk in response:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        return _stream()
    else:
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=all_messages,
            max_tokens=1024,
        )
        return response.choices[0].message.content
