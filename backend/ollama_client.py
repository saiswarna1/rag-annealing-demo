"""
Talks to the local Ollama server: model check, embeddings, chat (whole or streamed).

Prefixes required by the embedding model (e.g. nomic's "search_query: ")
are added here, so the rest of the code never has to think about them.
"""
from __future__ import annotations

from functools import lru_cache
from typing import AsyncIterator, Callable, Mapping, Sequence, TypeVar

import httpx
import ollama

from backend.config import Settings

T = TypeVar("T")


class OllamaError(RuntimeError):
    """Ollama is unreachable, or a model call failed."""


@lru_cache(maxsize=4)
def _client(base_url: str) -> ollama.Client:
    # Fail fast (5 s) if Ollama is unreachable; allow long reads for slow answers.
    return ollama.Client(host=base_url, timeout=httpx.Timeout(300.0, connect=5.0))


def _call(settings: Settings, what: str, fn: Callable[[], T]) -> T:
    try:
        return fn()
    except ollama.ResponseError as exc:
        raise OllamaError(f"{what} failed: {exc.error}") from exc
    except (ConnectionError, httpx.HTTPError) as exc:
        raise OllamaError(
            f"cannot reach Ollama at {settings.ollama_base_url} - is it running? (try: ollama serve)"
        ) from exc


def full_name(model: str) -> str:
    """Ollama treats 'qwen2.5' as 'qwen2.5:latest'."""
    return model if ":" in model else f"{model}:latest"


def installed_models(settings: Settings) -> list[str]:
    response = _call(settings, "listing models", lambda: _client(settings.ollama_base_url).list())
    return [m.model for m in response.models]


def is_installed(model: str, installed: Sequence[str]) -> bool:
    return full_name(model) in {full_name(m) for m in installed}


def embed_query(settings: Settings, text: str) -> list[float]:
    """Vector for a user question."""
    return _embed(settings, [settings.embed_query_prefix + text])[0]


def embed_documents(settings: Settings, texts: Sequence[str]) -> list[list[float]]:
    """Vectors for document chunks."""
    return _embed(settings, [settings.embed_doc_prefix + t for t in texts])


def _embed(settings: Settings, inputs: list[str]) -> list[list[float]]:
    # num_gpu 0 = no layers on the GPU: the embedding model runs on the CPU (EMBED_ON_CPU).
    options = {"num_gpu": 0} if settings.embed_on_cpu else None
    response = _call(
        settings,
        f"embedding with {settings.embed_model}",
        lambda: _client(settings.ollama_base_url).embed(model=settings.embed_model, input=inputs, options=options),
    )
    return [list(vec) for vec in response.embeddings]


def think(settings: Settings):
    """LLM_THINK for Ollama: None = the model's default, a level ("low"...), or True/False."""
    return {"": None, "true": True, "false": False}.get(settings.llm_think, settings.llm_think)


def chat(settings: Settings, messages: Sequence[Mapping[str, str]]) -> str:
    """Full answer from the LLM in one piece (the panels use chat_stream)."""
    response = _call(
        settings,
        f"chat with {settings.llm_model}",
        lambda: _client(settings.ollama_base_url).chat(
            model=settings.llm_model,
            messages=list(messages),
            think=think(settings),
            options={"temperature": settings.llm_temperature, "num_ctx": settings.llm_num_ctx},
        ),
    )
    return response.message.content


async def chat_stream(settings: Settings, messages: Sequence[Mapping[str, str]], *,
                      max_tokens: int, seed: int = 0) -> AsyncIterator[ollama.ChatResponse]:
    """The LLM's answer piece by piece (each part has .message.content, or .message.thinking
    while a thinking model thinks; the last has .done and Ollama's timings). Raises OllamaError.

    Each call has its own connection: when the caller stops reading (the user closed the
    page), the connection is closed and Ollama stops writing the answer.
    """
    client = ollama.AsyncClient(host=settings.ollama_base_url, timeout=httpx.Timeout(300.0, connect=5.0))
    try:
        stream = await client.chat(
            model=settings.llm_model,
            messages=list(messages),
            stream=True,
            think=think(settings),
            options={"temperature": settings.llm_temperature, "num_ctx": settings.llm_num_ctx,
                     "num_predict": max_tokens, "seed": seed},
        )
        async for part in stream:
            yield part
    except ollama.ResponseError as exc:
        raise OllamaError(f"chat with {settings.llm_model} failed: {exc.error}") from exc
    except (ConnectionError, httpx.HTTPError) as exc:
        raise OllamaError(
            f"cannot reach Ollama at {settings.ollama_base_url} - is it running? (try: ollama serve)"
        ) from exc
    finally:
        await client.close()
