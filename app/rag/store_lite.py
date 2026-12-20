from __future__ import annotations

import io
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from ..config import Settings
from .common import IngestError, clean_pages, extract_page_images, extract_pages, image_id_from_url
from .text_utils import GENERIC_DOC_WORDS, content_terms, normalize_word, stem, tokenize

logger = logging.getLogger("asuna.store")

_dense_possible = bool(os.getenv("EMBEDDING_API_KEY", "").strip())
EMBEDDING_MODEL = (
    os.getenv("EMBEDDING_MODEL", "jina-embeddings-v2-base-en").strip()
    if _dense_possible
    else "BM25 keyword search (no embeddings)"
)
RRF_K = 60
PAGE_NUMBER_RE = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$", re.IGNORECASE)
HEADER_NUMBER_RE = re.compile(r"\s+\d{1,4}$")
STOP_FOR_KEYWORDS = GENERIC_DOC_WORDS | {
    "their", "there", "these", "those", "which", "while", "where", "would", "could", "should",
    "about", "other", "after", "before", "between", "through", "under", "during", "often",
    "more", "most", "some", "than", "then", "them", "they", "this", "that", "with", "from",
    "have", "been", "were", "will", "into", "your", "each", "both", "very", "much", "many",
    "only", "over", "such", "when", "what", "how", "why", "who", "does", "not", "are", "for",
    "hour", "hours", "minute", "minutes", "time", "times", "day", "days", "week", "weeks",
    "night", "nights", "people", "person", "guide", "field", "thing", "things", "way", "ways", "point", "points",
    "level", "levels", "number", "numbers", "case", "part", "parts",
}


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class RAGStore:
    """In-memory store: BM25 always; hybrid (dense+BM25) when a hosted embedding API is configured."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.data_dir: Path = settings.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "],
            keep_separator="end",
            length_function=len,
        )

        # Hosted embedding config (optional). Defaults to Jina (free tier with API key).
        self._emb_base = os.getenv("EMBEDDING_BASE_URL", "https://api.jina.ai/v1").rstrip("/")
        self._emb_key = os.getenv("EMBEDDING_API_KEY", "").strip()
        self._emb_model = os.getenv("EMBEDDING_MODEL", "jina-embeddings-v2-base-en").strip()
        # 401 (bad/expired key) disables dense search for the whole process.
        self._dense_permanently_disabled = False
        # 429 (rate limit) uses a temporary cooldown instead of permanent disable.
        self._cooldown_until = 0.0
        self._cooldown_seconds = int(os.getenv("EMBEDDING_COOLDOWN_SECONDS", "60"))

        self._lock = threading.RLock()
        self._version = 0
        self._indexed_version = -1
        self._chunks: list[dict[str, Any]] = []
        self._entries: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._seeded_users: set[str] = set()

    @property
    def version(self) -> int:
        return self._version

    @property
    def dense_enabled(self) -> bool:
        if not self._emb_key:
            return False
        if self._dense_permanently_disabled:
            return False
        if time.time() < self._cooldown_until:
            return False
        return True

    @property
    def embedding_model(self) -> str:
        if not self.dense_enabled:
            return "BM25 keyword search (no embeddings)"
        return self._emb_model

    @property
    def dense_disabled_reason(self) -> str | None:
        if self._dense_permanently_disabled:
            return "HTTP 401"
        if time.time() < self._cooldown_until:
            remaining = int(self._cooldown_until - time.time())
            return f"HTTP 429 (retry in {remaining}s)"
        return None

    def _invalidate(self) -> None:
        self._version += 1
        self._entries = []
        self._bm25 = None

    def warmup(self) -> None:
        return None

    def health_check(self) -> dict[str, Any]:
        """Probe the hosted embedding API (if configured) and report its state."""
        if not self._emb_key:
            return {"dense": "not_configured", "reason": None}
        if self._dense_permanently_disabled:
            return {"dense": "disabled", "reason": "HTTP 401"}
        now = time.time()
        if now < self._cooldown_until:
            return {"dense": "cooldown", "reason": f"HTTP 429 (retry in {int(self._cooldown_until - now)}s)"}
        try:
            vecs = self._embed_texts(["health check"])
            if vecs:
                return {"dense": "ok", "reason": None}
            return {"dense": "degraded", "reason": self.dense_disabled_reason}
        except Exception as exc:  # noqa: BLE001
            return {"dense": "error", "reason": str(exc)[:200]}

    def _embed_texts(self, texts: list[str]) -> list[list[float]] | None:
        if not self.dense_enabled or not texts:
            return None
        try:
            with httpx.Client(timeout=60) as client:
                resp = client.post(
                    f"{self._emb_base}/embeddings",
                    headers={"Authorization": f"Bearer {self._emb_key}", "Content-Type": "application/json"},
                    json={"model": self._emb_model, "input": texts},
                )
            # 401: bad/expired key -> disable dense search for the whole process.
            if resp.status_code == 401:
                logger.warning("Embedding API returned 401; disabling dense search permanently (fallback to BM25).")
                with self._lock:
                    self._dense_permanently_disabled = True
                return None
            # 429: rate limit -> temporary cooldown, then retry; do not disable.
            if resp.status_code == 429:
                logger.warning("Embedding API returned 429; cooling down for %ss (fallback to BM25).", self._cooldown_seconds)
                with self._lock:
                    self._cooldown_until = time.time() + self._cooldown_seconds
                return None
            resp.raise_for_status()
            data = resp.json()
            items = data.get("data", [])
            items.sort(key=lambda x: x.get("index", 0))
            return [[float(v) for v in item["embedding"]] for item in items]
        except httpx.HTTPStatusError as exc:  # noqa: BLE001
            logger.warning("Embedding call failed: %s", exc)
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Embedding call failed: %s", exc)
            return None

    def _chunk_meta(self, chunk: dict[str, Any]) -> dict[str, Any]:
        return {
            "doc_id": chunk["doc_id"],
            "filename": chunk["filename"],
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "total_pages": chunk["total_pages"],
            "created_at": chunk["created_at"],
            "size_bytes": chunk["size_bytes"],
            "kind": chunk["kind"],
            "image_url": chunk.get("image_url") or "",
            "image_urls": list(chunk.get("image_urls") or []),
            "doc_image_url": chunk.get("doc_image_url") or "",
            "user_id": str(chunk.get("user_id") or "local"),
        }

    def document_count(self, user_id: str = "local") -> int:
        return len({c["doc_id"] for c in self._chunks if str(c.get("user_id") or "local") == user_id})

    def _collection_metadatas(self) -> list[dict[str, Any]]:
        return [self._chunk_meta(c) for c in self._chunks]

    def list_documents(self, user_id: str = "local") -> list[dict[str, Any]]:
        buckets: dict[str, dict[str, Any]] = {}
        for meta in self._collection_metadatas():
            if str(meta.get("user_id") or "local") != user_id:
                continue
            doc_id = str(meta.get("doc_id") or "")
            if not doc_id:
                continue
            bucket = buckets.setdefault(
                doc_id,
                {
                    "id": doc_id,
                    "filename": str(meta.get("filename") or "Untitled.pdf"),
                    "pages": int(meta.get("total_pages") or 1),
                    "chunks": 0,
                    "size_bytes": int(meta.get("size_bytes") or 0),
                    "created_at": str(meta.get("created_at") or ""),
                    "kind": str(meta.get("kind") or "pdf"),
                    "image_url": "",
                },
            )
            if not bucket["image_url"]:
                for field in ("doc_image_url", "image_url"):
                    if meta.get(field):
                        bucket["image_url"] = str(meta.get(field))
                        break
            bucket["chunks"] += 1
        return sorted(buckets.values(), key=lambda item: item["created_at"], reverse=True)

    def stats(self, user_id: str = "local") -> dict[str, int]:
        documents = self.list_documents(user_id)
        return {
            "documents": len(documents),
            "chunks": sum(doc["chunks"] for doc in documents),
            "pages": sum(doc["pages"] for doc in documents),
        }

    def ingest_pdf(self, filename: str, data: bytes, user_id: str = "local") -> dict[str, Any]:
        pages, total_pages = extract_pages(data)
        page_images = extract_page_images(data)
        doc_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        uploads_dir = self.data_dir / "uploads"
        page_image_urls: dict[int, list[str]] = {}
        doc_image_url = ""
        for page_number, image_list in page_images.items():
            for index, image_bytes in enumerate(image_list, start=1):
                image_id = f"{doc_id}-p{page_number}-{index}"
                try:
                    uploads_dir.mkdir(parents=True, exist_ok=True)
                    (uploads_dir / f"{image_id}.jpg").write_bytes(image_bytes)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not save extracted image %s", image_id)
                    continue
                image_url = f"/api/images/{image_id}"
                page_image_urls.setdefault(page_number, []).append(image_url)
                if not doc_image_url:
                    doc_image_url = image_url

        chunk_texts: list[str] = []
        chunks: list[dict[str, Any]] = []
        chunk_index = 0
        for page_number, page_text in pages:
            page_urls = page_image_urls.get(page_number, [])
            for piece in self.splitter.split_text(page_text):
                piece = piece.strip()
                if len(piece) < 20:
                    continue
                chunks.append(
                    {
                        "id": f"{doc_id}-{chunk_index:04d}",
                        "doc_id": doc_id,
                        "filename": filename,
                        "page": page_number,
                        "chunk_index": chunk_index,
                        "total_pages": total_pages,
                        "created_at": created_at,
                        "size_bytes": len(data),
                        "kind": "pdf",
                        "image_url": page_urls[0] if page_urls else "",
                        "image_urls": page_urls,
                        "doc_image_url": doc_image_url,
                        "user_id": user_id,
                        "text": piece,
                        "vector": [],
                    }
                )
                chunk_texts.append(piece)
                chunk_index += 1

        if not chunks:
            for urls in page_image_urls.values():
                for url in urls:
                    try:
                        (uploads_dir / f"{image_id_from_url(url)}.jpg").unlink(missing_ok=True)
                    except Exception:  # noqa: BLE001
                        pass
            raise IngestError("This PDF did not produce enough readable text to index.")

        vectors = self._embed_texts(chunk_texts)
        if vectors is None:
            vectors = [[] for _ in chunks]
        for chunk, vec in zip(chunks, vectors):
            chunk["vector"] = vec if vec else []

        with self._lock:
            self._chunks.extend(chunks)
            self._invalidate()

        logger.info("Indexed %s: %s pages, %s passages", filename, total_pages, len(chunks))
        return {
            "id": doc_id,
            "filename": filename,
            "pages": total_pages,
            "chunks": len(chunks),
            "size_bytes": len(data),
            "created_at": created_at,
        }

    def ingest_image(self, filename: str, data: bytes, description: str | None = None, user_id: str = "local") -> dict[str, Any]:
        try:
            from PIL import Image
        except Exception as exc:  # noqa: BLE001
            raise IngestError("Image support is not installed on this server.") from exc

        try:
            image = Image.open(io.BytesIO(data))
            image = image.convert("RGB")
            image.thumbnail((2000, 2000))
        except Exception as exc:  # noqa: BLE001
            raise IngestError("This file is not a valid image.") from exc

        uploads_dir = self.data_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        doc_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        normalized = io.BytesIO()
        image.save(normalized, format="JPEG", quality=88)
        normalized_bytes = normalized.getvalue()
        image_path = uploads_dir / f"{doc_id}.jpg"
        image_path.write_bytes(normalized_bytes)

        ocr_text = self._ocr_image_bytes(normalized_bytes)
        text_parts: list[str] = []
        if ocr_text:
            text_parts.append("Text found in the image:\n" + ocr_text)
        if description:
            text_parts.append("Image description:\n" + description.strip())
        if not text_parts:
            text_parts.append("Image uploaded: " + filename + ". No readable text was found in this image.")
        full_text = "\n\n".join(text_parts)

        chunk = {
            "id": f"{doc_id}-0000",
            "doc_id": doc_id,
            "filename": filename,
            "page": 1,
            "chunk_index": 0,
            "total_pages": 1,
            "created_at": created_at,
            "size_bytes": len(data),
            "kind": "image",
            "image_url": f"/api/images/{doc_id}",
            "image_urls": [f"/api/images/{doc_id}"],
            "doc_image_url": f"/api/images/{doc_id}",
            "user_id": user_id,
            "text": full_text,
            "vector": [],
        }

        vecs = self._embed_texts([full_text])
        if vecs:
            chunk["vector"] = vecs[0]

        with self._lock:
            self._chunks.append(chunk)
            self._invalidate()

        logger.info("Indexed image %s (%s characters)", filename, len(full_text))
        return {
            "id": doc_id,
            "filename": filename,
            "pages": 1,
            "chunks": 1,
            "size_bytes": len(data),
            "created_at": created_at,
            "kind": "image",
            "image_url": f"/api/images/{doc_id}",
        }

    def _ocr_image_bytes(self, data: bytes) -> str:
        try:
            import numpy as np
            from PIL import Image
            try:
                from rapidocr import RapidOCR
            except Exception:  # noqa: BLE001
                return ""
            image = Image.open(io.BytesIO(data)).convert("RGB")
            result = RapidOCR()(np.array(image))
            txts = getattr(result, "txts", None)
            if txts:
                return "\n".join(str(item).strip() for item in txts if str(item).strip())
        except Exception as exc:  # noqa: BLE001
            logger.warning("OCR failed for an image: %s", exc)
        return ""

    def ensure_sample_document(self, user_id: str, filename: str, data: bytes) -> bool:
        with self._lock:
            if user_id in self._seeded_users:
                return False
            if self.document_count(user_id) > 0:
                self._seeded_users.add(user_id)
                return False
            self.ingest_pdf(filename, data, user_id)
            self._seeded_users.add(user_id)
            return True

    def _user_owns_image(self, user_id: str, image_id: str) -> bool:
        with self._lock:
            for chunk in self._chunks:
                if str(chunk.get("user_id") or "local") != user_id:
                    continue
                doc_id = str(chunk.get("doc_id") or "")
                if image_id == doc_id or (doc_id and image_id.startswith(doc_id + "-")):
                    return True
                urls = [chunk.get("image_url")] + list(chunk.get("image_urls") or [])
                if any(url and image_id_from_url(str(url)) == image_id for url in urls):
                    return True
        return False

    def get_image_bytes(self, image_id: str, user_id: str = "local") -> bytes | None:
        if not self._user_owns_image(user_id, image_id):
            return None
        path = self.data_dir / "uploads" / f"{image_id}.jpg"
        try:
            return path.read_bytes() if path.is_file() else None
        except Exception:  # noqa: BLE001
            return None

    def delete_document(self, doc_id: str, user_id: str = "local") -> bool:
        with self._lock:
            removed = [
                c for c in self._chunks
                if c["doc_id"] == doc_id and str(c.get("user_id") or "local") == user_id
            ]
            if not removed:
                return False
            self._chunks = [
                c for c in self._chunks
                if not (c["doc_id"] == doc_id and str(c.get("user_id") or "local") == user_id)
            ]
            image_ids = {doc_id}
            for chunk in removed:
                for url in [chunk.get("image_url")] + list(chunk.get("image_urls") or []):
                    if url:
                        image_ids.add(image_id_from_url(str(url)))
            for image_id in image_ids:
                try:
                    (self.data_dir / "uploads" / f"{image_id}.jpg").unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not remove the stored image for %s", image_id)
            self._invalidate()
        logger.info("Deleted document %s", doc_id)
        return True

    def _ensure_index(self) -> None:
        if self._indexed_version == self._version:
            return
        entries: list[dict[str, Any]] = []
        for chunk in self._chunks:
            meta = self._chunk_meta(chunk)
            entries.append(
                {
                    "key": chunk["id"],
                    "chunk_id": chunk["id"],
                    "text": chunk["text"],
                    "meta": meta,
                }
            )

        bm25: BM25Okapi | None = None
        if entries:
            tokenized = [tokenize(entry["text"], stem_words=True) for entry in entries]
            bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)
            if bm25.idf:
                average_idf = sum(bm25.idf.values()) / len(bm25.idf)
                epsilon = max(0.05, 0.25 * abs(average_idf))
                bm25.idf = {term: (weight if weight > 0 else epsilon) for term, weight in bm25.idf.items()}

        self._entries = entries
        self._bm25 = bm25
        self._indexed_version = self._version

    def search(
        self,
        query: str,
        doc_ids: list[str] | None = None,
        user_id: str = "local",
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        query = (query or "").strip()
        allowed_docs = set(doc_ids) if doc_ids else None

        with self._lock:
            self._ensure_index()
            all_entries = list(self._entries)
            entries = [
                entry for entry in all_entries
                if str(entry["meta"].get("user_id") or "local") == user_id
            ]
            bm25 = self._bm25
            chunks = [
                chunk for chunk in self._chunks
                if str(chunk.get("user_id") or "local") == user_id
            ]

        if allowed_docs is not None:
            entries = [entry for entry in entries if str(entry["meta"].get("doc_id")) in allowed_docs]

        chunks_searched = len(entries)
        docs_searched = len({entry["meta"].get("doc_id") for entry in entries})
        vectors = [c.get("vector") or [] for c in chunks]
        has_dense = self.dense_enabled and any(v for v in vectors) and bool(query)
        strategy = (
            "Hybrid search: hosted embeddings + keyword (BM25), fused with RRF"
            if has_dense
            else "Keyword search (BM25)"
        )
        base_stats = {
            "chunks_searched": chunks_searched,
            "docs_searched": docs_searched,
            "strategy": strategy,
        }

        if not query or not entries:
            return [], self._confidence([]), {**base_stats, "passages_selected": 0, "candidates_found": 0}

        candidates: dict[str, dict[str, Any]] = {}

        def candidate_for(key: str, text: str, meta: dict[str, Any]) -> dict[str, Any]:
            if key not in candidates:
                candidates[key] = {"key": key, "text": text, "meta": meta}
            return candidates[key]

        # 1) Dense (hosted embeddings) search.
        if has_dense:
            qvec = self._embed_texts([query])
            if qvec:
                qv = qvec[0]
                scored: list[tuple[float, int]] = []
                for idx, chunk in enumerate(chunks):
                    vec = chunk.get("vector") or []
                    if allowed_docs is not None and str(chunk["doc_id"]) not in allowed_docs:
                        continue
                    if not vec:
                        continue
                    scored.append((_cosine(qv, vec), idx))
                scored.sort(key=lambda x: x[0], reverse=True)
                for rank, (sim, idx) in enumerate(scored[: self.settings.fetch_k], start=1):
                    chunk = chunks[idx]
                    meta = self._chunk_meta(chunk)
                    key = chunk["id"]
                    entry = candidate_for(key, chunk["text"], meta)
                    entry["dense_rank"] = rank
                    entry["dense_sim"] = max(0.0, float(sim))

        # 2) Keyword search through BM25.
        keyword_ranked: list[tuple[float, dict[str, Any]]] = []
        query_tokens = tokenize(query, stem_words=True)
        if bm25 is not None and query_tokens:
            try:
                scores = bm25.get_scores(query_tokens)
                for score, entry in zip(scores, all_entries):
                    if score <= 0:
                        continue
                    if str(entry["meta"].get("user_id") or "local") != user_id:
                        continue
                    doc_id = entry["meta"].get("doc_id")
                    if allowed_docs is not None and str(doc_id) not in allowed_docs:
                        continue
                    keyword_ranked.append((float(score), entry))
                keyword_ranked.sort(key=lambda pair: pair[0], reverse=True)
            except Exception:  # noqa: BLE001
                logger.exception("Keyword search failed; continuing with semantic search only")

        keyword_ranked = keyword_ranked[: max(8, self.settings.fetch_k // 2)]
        top_keyword_score = keyword_ranked[0][0] if keyword_ranked else 0.0
        query_term_set = set(query_tokens)
        for rank, (score, entry) in enumerate(keyword_ranked, start=1):
            candidate = candidate_for(entry["key"], entry["text"], entry["meta"])
            candidate["kw_rank"] = rank
            candidate["kw_score"] = score
            candidate["kw_relative"] = score / top_keyword_score if top_keyword_score else 0.0
            entry_terms = set(tokenize(entry["text"], stem_words=True))
            candidate["kw_coverage"] = len(query_term_set & entry_terms) / max(1, len(query_term_set))

        # 3) Reciprocal-rank fusion.
        for candidate in candidates.values():
            fused = 0.0
            if "dense_rank" in candidate:
                fused += 1.0 / (RRF_K + candidate["dense_rank"])
            if "kw_rank" in candidate:
                fused += 1.0 / (RRF_K + candidate["kw_rank"])
            candidate["rrf"] = fused

        ranked = sorted(
            candidates.values(),
            key=lambda item: (item["rrf"], item.get("dense_sim", 0.0), item.get("kw_score", 0.0)),
            reverse=True,
        )

        # 4) Pick a diverse top-k.
        top_k = self.settings.top_k
        doc_count = max(1, docs_searched)
        per_doc_cap = top_k if doc_count == 1 else 2
        max_rrf = ranked[0]["rrf"] if ranked else 1.0
        selected: list[dict[str, Any]] = []
        per_doc: Counter[str] = Counter()
        seen_token_sets: dict[str, list[set[str]]] = {}

        for candidate in ranked:
            if len(selected) >= top_k:
                break
            meta = candidate["meta"]
            doc_id = str(meta.get("doc_id") or "")
            if per_doc[doc_id] >= per_doc_cap:
                continue
            tokens = set(tokenize(candidate["text"]))
            previous = seen_token_sets.setdefault(doc_id, [])
            if any(
                len(tokens & other) / max(1, len(tokens | other)) > 0.82
                for other in previous
            ):
                continue
            previous.append(tokens)
            per_doc[doc_id] += 1
            selected.append(candidate)

        sources: list[dict[str, Any]] = []
        for number, candidate in enumerate(selected, start=1):
            meta = candidate["meta"]
            has_dense_hit = "dense_rank" in candidate
            has_keyword = "kw_rank" in candidate
            match_type = "hybrid" if (has_dense_hit and has_keyword) else ("semantic" if has_dense_hit else "keyword")
            relevance = round(candidate.get("dense_sim", 0.0), 4) if has_dense_hit else 0.0
            if has_dense_hit:
                relevance_pct = relevance
            else:
                relevance_pct = min(0.65, 0.25 + 0.4 * candidate.get("kw_relative", 0.0))
            sources.append(
                {
                    "n": number,
                    "chunk_id": candidate.get("key", ""),
                    "doc_id": str(meta.get("doc_id") or ""),
                    "filename": str(meta.get("filename") or "Untitled.pdf"),
                    "page": int(meta.get("page") or 1),
                    "text": candidate["text"],
                    "relevance": relevance,
                    "relevance_pct": round(max(0.05, min(1.0, relevance_pct)) * 100),
                    "match_score": round(candidate["rrf"] / max_rrf, 3) if max_rrf else 0.0,
                    "match": match_type,
                    "keyword_coverage": round(candidate.get("kw_coverage", 0.0), 3) if has_keyword else 0.0,
                    "kind": str(meta.get("kind") or "pdf"),
                    "image_url": str(meta.get("image_url") or ""),
                    "image_urls": [
                        str(url) for url in (meta.get("image_urls") or []) if url
                    ] or ([str(meta.get("image_url"))] if meta.get("image_url") else []),
                }
            )

        stats = {
            **base_stats,
            "passages_selected": len(sources),
            "candidates_found": len(ranked),
        }
        return sources, self._confidence(sources, has_dense), stats

    @staticmethod
    def _confidence(sources: list[dict[str, Any]], has_dense: bool = False) -> dict[str, Any]:
        if not sources:
            return {
                "level": "none",
                "label": "No passages found",
                "score": 0.0,
                "top_relevance": 0.0,
                "note": "No passage in your library matched this question.",
            }
        top_dense = max(float(source.get("relevance") or 0.0) for source in sources)
        keyword_coverage = max(float(source.get("keyword_coverage") or 0.0) for source in sources)
        keyword_signal = min(0.64, 0.34 + 0.30 * keyword_coverage) if keyword_coverage > 0 else 0.0
        score = max(top_dense, keyword_signal) if has_dense else keyword_signal
        keyword_driver = (not has_dense) or (keyword_signal > top_dense)
        if score >= 0.54:
            return {
                "level": "high",
                "label": "Strong grounding",
                "score": round(score, 3),
                "top_relevance": round(top_dense, 3),
                "note": (
                    "Exact terms from your question appear in the best passages. Open the citations to confirm."
                    if keyword_driver
                    else "The best passages match this question closely. Open the citations to confirm."
                ),
            }
        if score >= 0.36:
            return {
                "level": "medium",
                "label": "Moderate grounding",
                "score": round(score, 3),
                "top_relevance": round(top_dense, 3),
                "note": (
                    "Some terms from your question appear in the passages, but read the evidence before you rely on the answer."
                    if keyword_driver
                    else "The passages are related, but read the evidence before you rely on the answer."
                ),
            }
        return {
            "level": "low",
            "label": "Thin grounding",
            "score": round(score, 3),
            "top_relevance": round(top_dense, 3),
            "note": "The match is weak. Rephrase the question or add a PDF that covers this topic.",
        }

    def suggestions(self, user_id: str = "local") -> list[str]:
        with self._lock:
            self._ensure_index()
            entries = [
                entry for entry in self._entries
                if str(entry["meta"].get("user_id") or "local") == user_id
            ]
            bm25 = self._bm25

        if not entries or bm25 is None:
            return []

        documents = self.list_documents(user_id)
        term_scores: Counter[str] = Counter()
        term_counts: Counter[str] = Counter()
        display_forms: dict[str, Counter[str]] = {}

        for entry in entries:
            raw_tokens = tokenize(entry["text"])
            stemmed = [stem(word) for word in raw_tokens]
            for original, stemmed_word in zip(raw_tokens, stemmed):
                display_forms.setdefault(stemmed_word, Counter())[original] += 1
            for stemmed_word, tf in Counter(stemmed).items():
                if len(stemmed_word) < 4 or stemmed_word.isdigit() or stemmed_word in STOP_FOR_KEYWORDS:
                    continue
                idf = bm25.idf.get(stemmed_word, 0.0)
                term_scores[stemmed_word] += tf * max(idf, 0.05)
                term_counts[stemmed_word] += tf

        ranked_terms = sorted(term_scores, key=lambda term: (term_scores[term], term_counts[term]), reverse=True)
        keywords: list[str] = []
        for term in ranked_terms:
            forms = display_forms.get(term)
            if not forms:
                continue
            display = forms.most_common(1)[0][0]
            if display in keywords:
                continue
            keywords.append(display)
            if len(keywords) >= 4:
                break

        prompts: list[str] = []
        for document in documents[:2]:
            title = Path(document["filename"]).stem.replace("_", " ").replace("-", " ").strip()
            if title:
                title = title[0].upper() + title[1:]
            if len(title) > 44:
                title = title[:41].rstrip() + "…"
            if title:
                prompts.append(f'Summarize the key points of "{title}"')

        if keywords:
            prompts.append(f"What do the documents say about {keywords[0]}?")
        if len(keywords) >= 2:
            if len(documents) > 1:
                prompts.append(f"How do the documents connect {keywords[0]} and {keywords[1]}?")
            else:
                prompts.append(f"What are the most important details about {keywords[1]}?")
        if len(keywords) >= 3:
            if len(documents) > 1:
                prompts.append(f"What are the most important details about {keywords[2]}?")
            else:
                prompts.append(f"What should I know about {keywords[2]}?")

        unique: list[str] = []
        for prompt in prompts:
            if prompt not in unique:
                unique.append(prompt)
        return unique[:4]


__all__ = ["RAGStore", "IngestError", "EMBEDDING_MODEL", "clean_pages", "content_terms", "normalize_word"]
