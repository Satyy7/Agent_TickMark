"""SQLite cache of LLM responses. A hit costs $0 and makes results reproducible without a key."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import asdict
from pathlib import Path

from filings_rag.llm.types import BackendResult, ChatRequest, Usage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    request_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at REAL NOT NULL
)
"""


def _canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def cache_key(request: ChatRequest) -> str:
    """SHA-256 over provider, model, all parameters, messages, tools and prompt version."""
    payload = {
        "provider": request.provider,
        "model": request.model,
        "params": {**request.params, "max_tokens": request.max_tokens},
        "messages": request.messages,
        "tools": request.tools,
        "prompt_version": request.prompt_version,
    }
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


class LLMCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        with self._lock, self._conn:
            self._conn.execute(_SCHEMA)

    def get(self, key: str) -> BackendResult | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM llm_cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        data["usage"] = Usage(**data["usage"])
        return BackendResult(**data)

    def contains(self, key: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return row is not None

    def put(self, key: str, request: ChatRequest, result: BackendResult) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    request.provider,
                    request.model,
                    request.prompt_version,
                    _canonical(asdict(request)),
                    _canonical(asdict(result)),
                    time.time(),
                ),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
