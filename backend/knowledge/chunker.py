"""
Split text into overlapping chunks of about CHUNK_SIZE_CHARS characters.

Each chunk ends at the most natural place near the size limit: a blank line,
then a line break, then a sentence end (English "." or Japanese "。"), then a
comma or space. A cut in the middle of a word only happens when there is no
break at all in the second half of the chunk.

The next chunk starts CHUNK_OVERLAP_CHARS before the previous one ended (at a
word boundary), so a sentence cut at a chunk edge is still whole in one of them.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Sequence

# Preferred places to end a chunk, best first.
_BREAKS = ("\n\n", "\n", "。", ". ", "! ", "? ", "、", ", ", " ")
# Places to start the overlap, so it does not begin mid-word.
_STARTS = ("\n", "。", ". ", "、", " ")


@dataclass(frozen=True)
class Chunk:
    text: str
    start: int  # character offset of the chunk in the original text


def chunk_text(text: str, size: int, overlap: int) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")

    chunks: list[Chunk] = []
    pos, n = 0, len(text)
    while pos < n:
        end = min(pos + size, n)
        if end < n:
            end = _natural_end(text, pos, end, min_length=size // 2)

        piece = text[pos:end]
        stripped = piece.strip()
        if stripped:
            chunks.append(Chunk(stripped, pos + len(piece) - len(piece.lstrip())))
        if end >= n:
            break
        pos = _next_start(text, pos, end, overlap)
    return chunks


def page_of(offset: int, page_starts: Sequence[int]) -> int:
    """1-based page number that contains this character offset."""
    return max(1, bisect.bisect_right(page_starts, offset))


def _natural_end(text: str, pos: int, end: int, min_length: int) -> int:
    for sep in _BREAKS:
        i = text.rfind(sep, pos + min_length, end)
        if i != -1:
            return i + len(sep)
    return end  # no break anywhere in the second half: hard cut


def _next_start(text: str, pos: int, end: int, overlap: int) -> int:
    start = max(end - overlap, pos + 1)  # always move forward
    if start >= end:
        return end
    for sep in _STARTS:
        i = text.find(sep, start, end)
        if i != -1:
            return i + len(sep)
    return start
