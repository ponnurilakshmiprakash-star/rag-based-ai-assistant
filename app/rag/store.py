from __future__ import annotations

try:
    import chromadb  # noqa: F401
    _HAS_CHROMA = True
except Exception:  # noqa: BLE001
    _HAS_CHROMA = False

from .common import IngestError, clean_pages, extract_pages
from .text_utils import content_terms, normalize_word

if _HAS_CHROMA:
    from .store_chroma import RAGStore
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
else:
    from .store_lite import RAGStore
    EMBEDDING_MODEL = "BM25 keyword search (no embeddings)"

__all__ = ["RAGStore", "IngestError", "EMBEDDING_MODEL", "clean_pages", "content_terms", "normalize_word"]