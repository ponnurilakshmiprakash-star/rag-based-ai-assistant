from __future__ import annotations

import io
import logging
import math
import re
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from ..config import Settings
from .common import IngestError, clean_pages, extract_pages
from .text_utils import GENERIC_DOC_WORDS, content_terms, normalize_word, stem, tokenize

logger = logging.getLogger("asuna.store")

EMBEDDING_MODEL = "BM25 keyword search (no embeddings)"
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


class RAGStore:
    """In-memory BM25 keyword index (no embeddings, no persistent vector store)."""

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

        self._lock = threading.RLock()
        self._version = 0
        self._indexed_version = -1
        self._chunks: list[dict[str, Any]] = []
        self._entries: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def version(self) -> int:
        return self._version

    def _invalidate(self) -> None:
        self._version += 1
        self._entries = []
        self._bm25 = None

    def warmup(self) -> None:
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
            "image_url": chunk["image_url"],
        }

    def document_count(self) -> int:
        return len({c["doc_id"] for c in self._chunks})

    def _collection_metadatas(self) -> list[dict[str, Any]]:
        return [self._chunk_meta(c) for c in self._chunks]

    def list_documents(self) -> list[dict[str, Any]]:
        buckets: dict[str, dict[str, Any]] = {}
        for meta in self._collection_metadatas():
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
                    "image_url": str(meta.get("image_url") or ""),
                },
            )
            bucket["chunks"] += 1
        return sorted(buckets.values(), key=lambda item: item["created_at"], reverse=True)

    def stats(self) -> dict[str, int]:
        documents = self.list_documents()
        return {
            "documents": len(documents),
            "chunks": sum(doc["chunks"] for doc in documents),
            "pages": sum(doc["pages"] for doc in documents),
        }

    def ingest_pdf(self, filename: str, data: bytes) -> dict[str, Any]:
        pages, total_pages = extract_pages(data)
        doc_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        chunks: list[dict[str, Any]] = []
        chunk_index = 0
        for page_number, page_text in pages:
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
                        "image_url": "",
                        "text": piece,
                    }
                )
                chunk_index += 1

        if not chunks:
            raise IngestError("This PDF did not produce enough readable text to index.")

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

    def ingest_image(self, filename: str, data: bytes, description: str | None = None) -> dict[str, Any]:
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
            "text": full_text,
        }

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

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            before = len(self._chunks)
            self._chunks = [c for c in self._chunks if c["doc_id"] != doc_id]
            if len(self._chunks) == before:
                return False
            # remove stored image if any
            try:
                (self.data_dir / "uploads" / f"{doc_id}.jpg").unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                logger.warning("Could not remove the stored image for %s", doc_id)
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
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        query = (query or "").strip()
        allowed_docs = set(doc_ids) if doc_ids else None

        with self._lock:
            self._ensure_index()
            entries = list(self._entries)
            bm25 = self._bm25

        if allowed_docs is not None:
            entries = [entry for entry in entries if str(entry["meta"].get("doc_id")) in allowed_docs]

        chunks_searched = len(entries)
        docs_searched = len({entry["meta"].get("doc_id") for entry in entries})
        base_stats = {
            "chunks_searched": chunks_searched,
            "docs_searched": docs_searched,
            "strategy": "Keyword search (BM25)",
        }

        if not query or not entries:
            return [], self._confidence([]), {**base_stats, "passages_selected": 0, "candidates_found": 0}

        candidates: dict[str, dict[str, Any]] = {}

        def candidate_for(key: str, text: str, meta: dict[str, Any]) -> dict[str, Any]:
            if key not in candidates:
                candidates[key] = {"key": key, "text": text, "meta": meta}
            return candidates[key]

        keyword_ranked: list[tuple[float, dict[str, Any]]] = []
        query_tokens = tokenize(query, stem_words=True)
        if bm25 is not None and query_tokens:
            try:
                scores = bm25.get_scores(query_tokens)
                for score, entry in zip(scores, self._entries):
                    if score <= 0:
                        continue
                    doc_id = entry["meta"].get("doc_id")
                    if allowed_docs is not None and str(doc_id) not in allowed_docs:
                        continue
                    keyword_ranked.append((float(score), entry))
                keyword_ranked.sort(key=lambda pair: pair[0], reverse=True)
            except Exception:  # noqa: BLE001
                logger.exception("Keyword search failed")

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

        for candidate in candidates.values():
            candidate["rrf"] = 1.0 / (RRF_K + candidate.get("kw_rank", 999))

        ranked = sorted(
            candidates.values(),
            key=lambda item: (item.get("rrf", 0.0), item.get("kw_score", 0.0)),
            reverse=True,
        )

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
            kw_relative = candidate.get("kw_relative", 0.0)
            relevance_pct = min(0.65, 0.25 + 0.4 * kw_relative)
            sources.append(
                {
                    "n": number,
                    "chunk_id": candidate.get("key", ""),
                    "doc_id": str(meta.get("doc_id") or ""),
                    "filename": str(meta.get("filename") or "Untitled.pdf"),
                    "page": int(meta.get("page") or 1),
                    "text": candidate["text"],
                    "relevance": 0.0,
                    "relevance_pct": round(max(0.05, min(1.0, relevance_pct)) * 100),
                    "match_score": round(candidate["rrf"] / max_rrf, 3) if max_rrf else 0.0,
                    "match": "keyword",
                    "keyword_coverage": round(candidate.get("kw_coverage", 0.0), 3),
                    "kind": str(meta.get("kind") or "pdf"),
                    "image_url": str(meta.get("image_url") or ""),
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
        keyword_coverage = max(float(source.get("keyword_coverage") or 0.0) for source in sources)
        score = min(0.64, 0.34 + 0.30 * keyword_coverage) if keyword_coverage > 0 else 0.0
        if score >= 0.54:
            return {
                "level": "high",
                "label": "Strong grounding",
                "score": round(score, 3),
                "top_relevance": 0.0,
                "note": "Exact terms from your question appear in the best passages. Open the citations to confirm.",
            }
        if score >= 0.36:
            return {
                "level": "medium",
                "label": "Moderate grounding",
                "score": round(score, 3),
                "top_relevance": 0.0,
                "note": "Some terms from your question appear in the passages, but read the evidence before you rely on the answer.",
            }
        return {
            "level": "low",
            "label": "Thin grounding",
            "score": round(score, 3),
            "top_relevance": 0.0,
            "note": "The match is weak. Rephrase the question or add a PDF that covers this topic.",
        }

    def suggestions(self) -> list[str]:
        with self._lock:
            self._ensure_index()
            entries = list(self._entries)
            bm25 = self._bm25

        if not entries or bm25 is None:
            return []

        documents = self.list_documents()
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