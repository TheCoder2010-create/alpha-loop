"""kb.py — knowledge base: storage and retrieval of loop artefacts."""
from __future__ import annotations

from typing import Any


class KnowledgeBase:
    """Persists and retrieves artefacts across loop iterations.

    Placeholder — backend (vector store, graph DB, etc.) to be wired up.
    """

    def store(self, key: str, value: Any) -> None:
        raise NotImplementedError

    def retrieve(self, query: str, top_k: int = 5) -> list[Any]:
        raise NotImplementedError

    def delete(self, key: str) -> None:
        raise NotImplementedError
