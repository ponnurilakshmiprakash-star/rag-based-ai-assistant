from __future__ import annotations

import os

try:
    import chromadb  # noqa: F401
    _HAS_CHROMA = True
except Exception:  # noqa: BLE001
    _HAS_CHROMA = False

from ..auth import is_production
from .common import IngestError, clean_pages, extract_pages
from .text_utils import content_terms, normalize_word


def _use_remote_store() -> bool:
    backend = (os.getenv("STORAGE_BACKEND", "") or "").strip().lower()
    if backend in {"upstash", "redis", "remote"}:
        return True
    if backend in {"local", "chroma", "memory"}:
        return False
    return is_production()


if _use_remote_store():
    from .store_remote import RAGStore, EMBEDDING_MODEL
elif _HAS_CHROMA:
    from .store_chroma import RAGStore, EMBEDDING_MODEL
else:
    from .store_lite import RAGStore, EMBEDDING_MODEL

__all__ = ["RAGStore", "IngestError", "EMBEDDING_MODEL", "clean_pages", "content_terms", "normalize_word"]
