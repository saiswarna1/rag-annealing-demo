"""
Find the documents in data/raw/ and fingerprint them.

A fingerprint is the SHA-256 hash of a file's contents: change one byte and
it changes, rename the file and it stays the same. To keep scans cheap, a
file whose size and modified-time match the previous scan keeps its previous
fingerprint without being read again.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# A file modified less than this many seconds ago is probably still being
# copied, so it is left for the next scan.
SETTLE_SECONDS = 5

_IGNORED_PREFIXES = (".", "~$")                       # hidden files, Office lock files
_IGNORED_SUFFIXES = (".tmp", ".part", ".crdownload", ".swp")


@dataclass(frozen=True)
class FileInfo:
    key: str      # path inside data/raw with "/" separators - the file's name everywhere
    path: Path
    size: int
    mtime: float


def scan(raw_dir: Path) -> dict[str, FileInfo]:
    files: dict[str, FileInfo] = {}
    for path in sorted(raw_dir.rglob("*")):
        relative = path.relative_to(raw_dir)
        if any(part.startswith(_IGNORED_PREFIXES) for part in relative.parts):
            continue
        if path.name.lower().endswith(_IGNORED_SUFFIXES) or not path.is_file():
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:  # deleted while scanning
            continue
        key = relative.as_posix()
        files[key] = FileInfo(key, path, stat.st_size, stat.st_mtime)
    return files


def is_settled(info: FileInfo, settle_seconds: float, now: Optional[float] = None) -> bool:
    return (now if now is not None else time.time()) - info.mtime >= settle_seconds


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
