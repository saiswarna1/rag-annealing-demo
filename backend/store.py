"""
ChromaDB access. Chroma runs in its own container; we talk to it over HTTP.

One collection per embedding model (see Settings.collection_name). Vectors are
always made by us (nomic via Ollama) - Chroma's own embedding model is never
used, so Chroma never tries to download anything.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional, Sequence, TypeVar

import chromadb
import httpx
import numpy as np
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from backend.config import Settings

T = TypeVar("T")


class StoreError(RuntimeError):
    """ChromaDB is unreachable."""


@lru_cache(maxsize=4)
def _client(host: str, port: int) -> chromadb.ClientAPI:
    # Telemetry off: nothing is sent outside this machine.
    return chromadb.HttpClient(host=host, port=port, settings=ChromaSettings(anonymized_telemetry=False))


def call(settings: Settings, fn: Callable[[chromadb.ClientAPI], T]) -> T:
    """Run fn with a Chroma client; connection problems become StoreError."""
    try:
        return fn(_client(settings.chroma_host, settings.chroma_port))
    except (httpx.HTTPError, ConnectionError) as exc:
        raise _unreachable(settings, exc) from exc
    except ValueError as exc:
        # chromadb reports "server down" (when first connecting) as a plain ValueError.
        if "connect" in str(exc).lower():
            raise _unreachable(settings, exc) from exc
        raise


def _unreachable(settings: Settings, exc: Exception) -> StoreError:
    return StoreError(
        f"cannot reach ChromaDB at {settings.chroma_host}:{settings.chroma_port} - "
        f"is the chroma container running? ({exc})"
    )


def ping(settings: Settings) -> None:
    """Raises StoreError if ChromaDB does not answer."""
    call(settings, lambda client: client.heartbeat())


def current_collection(settings: Settings, client: chromadb.ClientAPI) -> chromadb.Collection:
    """The collection for the current embedding model (created on first use, cosine distance)."""
    return client.get_or_create_collection(
        settings.collection_name,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embed_model": settings.embed_model},
    )


def chunk_count(settings: Settings, source: Optional[str] = None) -> Optional[int]:
    """Chunks in the current collection (only those of `source` if given).
    None if the collection does not exist yet."""
    def count(client: chromadb.ClientAPI) -> Optional[int]:
        try:
            collection = client.get_collection(settings.collection_name, embedding_function=None)
        except NotFoundError:
            return None
        if source is None:
            return collection.count()
        return len(collection.get(where={"source": source}, include=[])["ids"])

    return call(settings, count)


def sources(settings: Settings) -> set[str]:
    """Every source file that has chunks in the current collection."""
    def run(client: chromadb.ClientAPI) -> set[str]:
        try:
            collection = client.get_collection(settings.collection_name, embedding_function=None)
        except NotFoundError:
            return set()
        metadatas = collection.get(include=["metadatas"])["metadatas"] or []
        return {m["source"] for m in metadatas if m and "source" in m}

    return call(settings, run)


def chunks_of(settings: Settings, source: str) -> list[tuple[int, Optional[int], str]]:
    """One file's chunks in the current collection, in order: (chunk number, page or None, text)."""
    def run(client: chromadb.ClientAPI) -> list[tuple[int, Optional[int], str]]:
        try:
            collection = client.get_collection(settings.collection_name, embedding_function=None)
        except NotFoundError:
            return []
        found = collection.get(where={"source": source}, include=["documents", "metadatas"])
        rows = [(int((m or {}).get("chunk", 0)), (m or {}).get("page"), text or "")
                for m, text in zip(found["metadatas"] or [], found["documents"] or [])]
        return sorted(rows, key=lambda row: row[0])

    return call(settings, run)


@dataclass(frozen=True)
class Hits:
    """Chunks found for a question, most similar first."""
    ids: list[str]
    texts: list[str]
    metadatas: list[dict]
    embeddings: np.ndarray   # one row per chunk


def nearest(settings: Settings, vector: Sequence[float], n: int) -> Hits:
    """The n chunks closest to `vector` in the current collection, with their stored vectors.
    Fewer if the collection is smaller; none if nothing has been loaded yet."""
    def run(client: chromadb.ClientAPI) -> Hits:
        try:
            collection = client.get_collection(settings.collection_name, embedding_function=None)
        except NotFoundError:
            return Hits([], [], [], np.zeros((0, 0)))
        result = collection.query(
            query_embeddings=[list(vector)],
            n_results=n,
            include=["documents", "metadatas", "embeddings"],
        )
        ids = list(result["ids"][0]) if result["ids"] else []
        if not ids:
            return Hits([], [], [], np.zeros((0, 0)))
        return Hits(
            ids=ids,
            texts=list(result["documents"][0]),
            metadatas=[dict(m or {}) for m in result["metadatas"][0]],
            embeddings=np.asarray(result["embeddings"][0], dtype=float),
        )

    return call(settings, run)


def delete_source(settings: Settings, collection_name: str, source: str) -> None:
    """Delete every chunk of one file from one collection (no-op if the collection is gone)."""
    def delete(client: chromadb.ClientAPI) -> None:
        try:
            collection = client.get_collection(collection_name, embedding_function=None)
        except NotFoundError:
            return
        collection.delete(where={"source": source})

    call(settings, delete)
