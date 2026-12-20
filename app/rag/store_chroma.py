from __future__ import annotations

import io
import json
import logging
import math
import re
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from ..config import Settings
from .common import IngestError, clean_pages, extract_page_images, extract_pages, image_id_from_url
from .embeddings import LocalEmbeddings
from .text_utils import GENERIC_DOC_WORDS, content_terms, normalize_word, stem, tokenize

logger = logging.getLogger("asuna.store")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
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

def _source_image_urls(meta: dict[str, Any]) -> list[str]:
    try:
        urls = json.loads(str(meta.get("image_urls_json") or "[]"))
    except Exception:  # noqa: BLE001
        urls = []
    if not isinstance(urls, list) or not urls:
        image_url = str(meta.get("image_url") or "")
        return [image_url] if image_url else []
    return [str(url) for url in urls if url]


class RAGStore:
    """Chroma vector store + BM25 keyword index with reciprocal-rank fusion."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.data_dir: Path = settings.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.embeddings = LocalEmbeddings()
        self.client = chromadb.PersistentClient(
            path=str(self.data_dir / "chroma"),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.vector_store = Chroma(
            client=self.client,
            collection_name="asuna",
            embedding_function=self.embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "],
            keep_separator="end",
            length_function=len,
        )

        self._lock = threading.RLock()
        self._version = 0
        self._indexed_version = -1
        self._entries: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._seeded_users: set[str] = set()

    # ------------------------------------------------------------------ basics
    @property
    def version(self) -> int:
        return self._version

    @property
    def dense_enabled(self) -> bool:
        return True

    @property
    def embedding_model(self) -> str:
        return EMBEDDING_MODEL

    @property
    def dense_disabled_reason(self) -> str | None:
        return None

    def _invalidate(self) -> None:
        self._version += 1
        self._entries = []
        self._bm25 = None

    def warmup(self) -> None:
        self.embeddings.embed_query("warm up")

    def health_check(self) -> dict[str, Any]:
        """Probe the local embedding model and report its state."""
        try:
            vec = self.embeddings.embed_query("health check")
            if vec:
                return {"dense": "ok", "reason": None}
            return {"dense": "degraded", "reason": "empty embedding"}
        except Exception as exc:  # noqa: BLE001
            return {"dense": "error", "reason": str(exc)[:200]}

    def document_count(self, user_id: str = "local") -> int:
        return len(self.list_documents(user_id))

    def _collection_metadatas(self) -> list[dict[str, Any]]:
        data = self.vector_store.get(include=["metadatas"])
        return [meta or {} for meta in (data.get("metadatas") or [])]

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

    # ---------------------------------------------------------------- ingestion
    def ingest_pdf(self, filename: str, data: bytes, user_id: str = "local") -> dict[str, Any]:
        pages, total_pages = extract_pages(data)
        page_images = extract_page_images(data)
        doc_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        uploads_dir = self.data_dir / "uploads"
        page_image_urls: dict[int, list[str]] = {}
        created_image_ids: list[str] = []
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
                created_image_ids.append(image_id)
                image_url = f"/api/images/{image_id}"
                page_image_urls.setdefault(page_number, []).append(image_url)
                if not doc_image_url:
                    doc_image_url = image_url

        chunks: list[Document] = []
        ids: list[str] = []
        chunk_index = 0
        for page_number, page_text in pages:
            page_urls = page_image_urls.get(page_number, [])
            for piece in self.splitter.split_text(page_text):
                piece = piece.strip()
                if len(piece) < 20:
                    continue
                chunk_id = f"{doc_id}-{chunk_index:04d}"
                chunks.append(
                    Document(
                        page_content=piece,
                        metadata={
                            "doc_id": doc_id,
                            "filename": filename,
                            "page": page_number,
                            "chunk_index": chunk_index,
                            "total_pages": total_pages,
                            "created_at": created_at,
                            "size_bytes": len(data),
                            "kind": "pdf",
                            "image_url": page_urls[0] if page_urls else "",
                            "image_urls_json": json.dumps(page_urls),
                            "doc_image_url": doc_image_url,
                            "user_id": user_id,
                        },
                    )
                )
                ids.append(chunk_id)
                chunk_index += 1

        if not chunks:
            for image_id in created_image_ids:
                try:
                    (uploads_dir / f"{image_id}.jpg").unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    pass
            raise IngestError("This PDF did not produce enough readable text to index.")

        batch_size = 32
        added_ids: list[str] = []
        try:
            for start in range(0, len(chunks), batch_size):
                batch_docs = chunks[start : start + batch_size]
                batch_ids = ids[start : start + batch_size]
                self.vector_store.add_documents(batch_docs, ids=batch_ids)
                added_ids.extend(batch_ids)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Indexing failed for %s", filename)
            if added_ids:
                try:
                    self.vector_store.delete(ids=added_ids)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not roll back partial chunks for %s", filename)
            for image_id in created_image_ids:
                try:
                    (uploads_dir / f"{image_id}.jpg").unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    pass
            raise IngestError("This PDF could not be indexed. Check the server logs for details.") from exc

        with self._lock:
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
        """Index an image using local OCR and an optional model description."""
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

        chunk_id = f"{doc_id}-0000"
        chunk = Document(
            page_content=full_text,
            metadata={
                "doc_id": doc_id,
                "filename": filename,
                "page": 1,
                "chunk_index": 0,
                "total_pages": 1,
                "created_at": created_at,
                "size_bytes": len(data),
                "kind": "image",
                "image_url": f"/api/images/{doc_id}",
                "image_urls_json": json.dumps([f"/api/images/{doc_id}"]),
                "doc_image_url": f"/api/images/{doc_id}",
                "user_id": user_id,
            },
        )
        try:
            self.vector_store.add_documents([chunk], ids=[chunk_id])
        except Exception as exc:  # noqa: BLE001
            logger.exception("Indexing failed for image %s", filename)
            try:
                image_path.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass
            raise IngestError("This image could not be indexed. Check the server logs for details.") from exc

        with self._lock:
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

    def _ocr_engine(self):
        if getattr(self, "_rapid_ocr", None) is None:
            from rapidocr import RapidOCR
            self._rapid_ocr = RapidOCR()
        return self._rapid_ocr

    def _ocr_image_bytes(self, data: bytes) -> str:
        try:
            from PIL import Image
            import numpy as np
            image = Image.open(io.BytesIO(data)).convert("RGB")
            result = self._ocr_engine()(np.array(image))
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
        try:
            data = self.vector_store.get(where={"user_id": user_id}, include=["metadatas"])
        except Exception:  # noqa: BLE001
            return False
        for meta in data.get("metadatas") or []:
            meta = meta or {}
            doc_id = str(meta.get("doc_id") or "")
            if doc_id and (image_id == doc_id or image_id.startswith(doc_id + "-")):
                return True
            for url in _source_image_urls(meta):
                if image_id_from_url(url) == image_id:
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
            data = self.vector_store.get(where={"doc_id": doc_id}, include=["metadatas"])
            ids = list(data.get("ids") or [])
            metas = data.get("metadatas") or []
            owned_ids: list[str] = []
            owned_metas: list[dict[str, Any]] = []
            for chunk_id, meta in zip(ids, metas):
                meta = meta or {}
                if str(meta.get("user_id") or "local") != user_id:
                    continue
                owned_ids.append(chunk_id)
                owned_metas.append(meta)
            if not owned_ids:
                return False
            image_ids = {doc_id}
            for meta in owned_metas:
                if meta.get("image_url"):
                    image_ids.add(image_id_from_url(str(meta.get("image_url"))))
                try:
                    urls = json.loads(str(meta.get("image_urls_json") or "[]"))
                except Exception:  # noqa: BLE001
                    urls = []
                for url in urls if isinstance(urls, list) else []:
                    if url:
                        image_ids.add(image_id_from_url(str(url)))
            for image_id in image_ids:
                try:
                    (self.data_dir / "uploads" / f"{image_id}.jpg").unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not remove the stored image for %s", image_id)
            self.vector_store.delete(ids=owned_ids)
            self._invalidate()
        logger.info("Deleted document %s (%s passages)", doc_id, len(owned_ids))
        return True

    # ------------------------------------------------------------------ indexing
    def _ensure_index(self) -> None:
        if self._indexed_version == self._version:
            return
        data = self.vector_store.get(include=["documents", "metadatas"])
        raw_ids = data.get("ids") or []
        raw_docs = data.get("documents") or []
        raw_metas = data.get("metadatas") or []
        entries: list[dict[str, Any]] = []
        for chunk_id, text, meta in zip(raw_ids, raw_docs, raw_metas):
            if not text:
                continue
            meta = meta or {}
            doc_id = str(meta.get("doc_id") or "")
            chunk_index = int(meta.get("chunk_index") or 0)
            entries.append(
                {
                    "key": f"{doc_id}:{chunk_index}",
                    "chunk_id": str(chunk_id),
                    "text": text,
                    "meta": meta,
                }
            )

        bm25: BM25Okapi | None = None
        if entries:
            tokenized = [tokenize(entry["text"], stem_words=True) for entry in entries]
            bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)
            # BM25Okapi gives negative weights to terms that occur in more than half
            # of the chunks. Replace them with a small positive weight.
            if bm25.idf:
                average_idf = sum(bm25.idf.values()) / len(bm25.idf)
                epsilon = max(0.05, 0.25 * abs(average_idf))
                bm25.idf = {term: (weight if weight > 0 else epsilon) for term, weight in bm25.idf.items()}

        self._entries = entries
        self._bm25 = bm25
        self._indexed_version = self._version

    # -------------------------------------------------------------------- search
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

        if allowed_docs is not None:
            entries = [entry for entry in entries if str(entry["meta"].get("doc_id")) in allowed_docs]

        chunks_searched = len(entries)
        docs_searched = len({entry["meta"].get("doc_id") for entry in entries})
        base_stats = {
            "chunks_searched": chunks_searched,
            "docs_searched": docs_searched,
            "strategy": "Hybrid search: embeddings + keyword (BM25), fused with RRF",
        }

        if not query or not entries:
            return [], self._confidence([]), {**base_stats, "passages_selected": 0, "candidates_found": 0}

        # 1) Semantic search through Chroma.
        dense_results: list[tuple[Document, float]] = []
        try:
            dense_filter: dict[str, Any] = {"user_id": user_id}
            if allowed_docs:
                dense_filter = {"$and": [{"user_id": user_id}, {"doc_id": {"$in": sorted(allowed_docs)}}]}
            dense_results = self.vector_store.similarity_search_with_score(
                query,
                k=min(self.settings.fetch_k, max(1, chunks_searched)),
                filter=dense_filter,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Semantic search failed; continuing with keyword search only")

        candidates: dict[str, dict[str, Any]] = {}

        def candidate_for(key: str, text: str, meta: dict[str, Any]) -> dict[str, Any]:
            if key not in candidates:
                candidates[key] = {"key": key, "text": text, "meta": meta}
            return candidates[key]

        for rank, (document, distance) in enumerate(dense_results, start=1):
            meta = document.metadata or {}
            doc_id = str(meta.get("doc_id") or "")
            chunk_index = int(meta.get("chunk_index") or 0)
            key = f"{doc_id}:{chunk_index}"
            relevance = max(0.0, min(1.0, 1.0 - float(distance)))
            entry = candidate_for(key, document.page_content, meta)
            entry["dense_rank"] = rank
            entry["dense_sim"] = relevance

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

        # 4) Pick a diverse top-k: cap passages per document and skip near-duplicates.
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
            has_dense = "dense_rank" in candidate
            has_keyword = "kw_rank" in candidate
            match_type = "hybrid" if (has_dense and has_keyword) else ("semantic" if has_dense else "keyword")
            relevance = round(candidate.get("dense_sim", 0.0), 4) if has_dense else 0.0
            if has_dense:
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
                    "image_urls": _source_image_urls(meta),
                }
            )

        stats = {
            **base_stats,
            "passages_selected": len(sources),
            "candidates_found": len(ranked),
        }
        return sources, self._confidence(sources), stats

    @staticmethod
    def _confidence(sources: list[dict[str, Any]]) -> dict[str, Any]:
        if not sources:
            return {
                "level": "none",
                "label": "No passages found",
                "score": 0.0,
                "top_relevance": 0.0,
                "note": "No passage in your library matched this question.",
            }
        top_dense = max(float(source.get("relevance") or 0.0) for source in sources)
        # Exact-term questions (names, numbers, acronyms) often score low on
        # cosine similarity. A strong keyword hit with good term coverage is
        # also a real grounding signal, so combine both.
        keyword_coverage = max(float(source.get("keyword_coverage") or 0.0) for source in sources)
        keyword_signal = min(0.64, 0.34 + 0.30 * keyword_coverage) if keyword_coverage > 0 else 0.0
        score = max(top_dense, keyword_signal)
        keyword_driver = keyword_signal > top_dense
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

    # ---------------------------------------------------------------- suggestions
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


# Re-exported for the assistant fallback and tests.
__all__ = ["RAGStore", "IngestError", "EMBEDDING_MODEL", "clean_pages", "content_terms", "normalize_word"]
