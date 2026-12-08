"""
Puts one document's chunks into ChromaDB (and takes them out again).

Each chunk is stored with its embedding (made by the embedding model in .env
via Ollama) and metadata: source file, chunk number, page (PDFs), fingerprint,
and how the file was read. Chunk ids are "<file-id>:<chunk number>" where
file-id comes from the file name, so re-indexing a file replaces exactly its
own chunks and nothing else.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Iterable, Optional, Sequence

from backend import ollama_client, store
from backend.config import Settings
from backend.knowledge.chunker import Chunk, page_of

EMBED_BATCH = 32  # chunks per call to Ollama


class Interrupted(Exception):
    """The app is shutting down; the file will be indexed again at the next start."""


class ChromaIndex:
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def collection_name(self) -> str:
        return self.settings.collection_name

    def add(
        self,
        source: str,
        fingerprint: str,
        method: str,
        chunks: Sequence[Chunk],
        page_starts: Optional[Sequence[int]],
        should_stop: Callable[[], bool] = lambda: False,
    ) -> int:
        """Replace this file's chunks in the current collection. Returns the number stored."""
        file_id = hashlib.sha1(source.encode()).hexdigest()[:16]
        store.delete_source(self.settings, self.collection_name, source)

        for first in range(0, len(chunks), EMBED_BATCH):
            if should_stop():
                raise Interrupted()
            batch = chunks[first:first + EMBED_BATCH]
            vectors = ollama_client.embed_documents(self.settings, [c.text for c in batch])
            ids, metadatas = [], []
            for number, chunk in enumerate(batch, start=first):
                ids.append(f"{file_id}:{number:05d}")
                meta = {"source": source, "chunk": number, "fingerprint": fingerprint, "method": method}
                if page_starts:
                    meta["page"] = page_of(chunk.start, page_starts)
                metadatas.append(meta)

            store.call(self.settings, lambda client: store.current_collection(self.settings, client).add(
                ids=ids, embeddings=vectors, documents=[c.text for c in batch], metadatas=metadatas))
        return len(chunks)

    def remove(self, source: str, collections: Iterable[str]) -> None:
        """Delete this file's chunks from every collection it was indexed in."""
        for name in collections:
            store.delete_source(self.settings, name, source)

    def count(self) -> int:
        return store.chunk_count(self.settings) or 0

    def count_source(self, source: str) -> int:
        return store.chunk_count(self.settings, source) or 0

    def sources(self) -> set[str]:
        return store.sources(self.settings)

    def chunks(self, source: str) -> list[tuple[int, Optional[int], str]]:
        """This file's chunks as stored: (chunk number, page or None, text)."""
        return store.chunks_of(self.settings, source)
