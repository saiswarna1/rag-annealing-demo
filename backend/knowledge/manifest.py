"""
data/knowledge.json - the record of every document and what has been done with it.

Written atomically (a temp file is written, then swapped in), so a crash or
power cut can never leave a half-written file. If the file is unreadable
anyway, it is moved aside and rebuilt: the documents are simply indexed again.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

log = logging.getLogger("rag.knowledge")

VERSION = 1


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self._files: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            files = data["files"]
            if not isinstance(files, dict):
                raise ValueError("'files' is not an object")
            self._files = files
        except (OSError, ValueError, KeyError, TypeError) as exc:
            backup = self.path.with_name(f"{self.path.name}.broken-{datetime.now():%Y%m%d-%H%M%S}")
            os.replace(self.path, backup)
            log.warning("%s was unreadable (%s) - moved it to %s; all documents will be indexed again",
                        self.path.name, exc, backup.name)

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._files)

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            entry = self._files.get(key)
            return copy.deepcopy(entry) if entry is not None else None

    def put(self, key: str, entry: dict) -> None:
        with self._lock:
            self._files[key] = copy.deepcopy(entry)
            self._save()

    def remove(self, key: str) -> None:
        with self._lock:
            if self._files.pop(key, None) is not None:
                self._save()

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return copy.deepcopy(self._files)

    def _save(self) -> None:
        write_json_atomic(self.path, {"version": VERSION, "updated_at": now_iso(), "files": self._files})


def write_json_atomic(path: Path, data: dict) -> None:
    """Write a temp file next to `path`, then swap it in: never a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)  # temp files start private; the record should be readable like any file
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
