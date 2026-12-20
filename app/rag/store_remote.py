from __future__ import annotations

import base64
import json
import logging
import os
import re
import struct
import threading
import time
from typing import Any

import httpx

from ..config import Settings
from .common import image_id_from_url
from .store_lite import EMBEDDING_MODEL, RAGStore as LiteRAGStore

logger = logging.getLogger("asuna.store")

IMAGE_PART_CHARS = 4_000_000  # base64 chars per Redis value; keeps each request under Upstash's 10 MB limit.


class SharedStorageError(RuntimeError):
    """Raised when the shared Upstash Redis store fails."""


def _encode_vector(vector: list[float]) -> str:
    if not vector:
        return ""
    packed = struct.pack(f"<{len(vector)}f", *[float(v) for v in vector])
    return base64.b64encode(packed).decode("ascii")


def _decode_vector(raw: str) -> list[float]:
    if not raw:
        return []
    try:
        data = base64.b64decode(raw)
        return list(struct.unpack(f"<{len(data) // 4}f", data))
    except Exception:  # noqa: BLE001
        return []


def _serialize_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    out = dict(chunk)
    vector = out.pop("vector", None) or []
    out["vector_b64"] = _encode_vector(vector)
    return out


def _deserialize_chunk(raw: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    chunk = dict(raw)
    vector_b64 = chunk.pop("vector_b64", "")
    chunk["vector"] = _decode_vector(str(vector_b64 or ""))
    return chunk


def _chunk_image_ids(chunks: list[dict[str, Any]], doc_id: str) -> set[str]:
    image_ids = {doc_id}
    for chunk in chunks:
        urls = list(chunk.get("image_urls") or [])
        if chunk.get("image_url"):
            urls.append(chunk["image_url"])
        for url in urls:
            if url:
                image_ids.add(image_id_from_url(str(url)))
    return image_ids


def _safe_user(user_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(user_id or "local"))


class _UpstashClient:
    def __init__(self) -> None:
        url = (
            os.getenv("UPSTASH_REDIS_REST_URL", "").strip()
            or os.getenv("KV_REST_API_URL", "").strip()
        ).rstrip("/")
        token = (
            os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
            or os.getenv("KV_REST_API_TOKEN", "").strip()
        )
        if not url or not token or not (url.startswith("http://") or url.startswith("https://")):
            raise SharedStorageError(
                "Shared Redis storage is not configured. Set UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN."
            )
        self.url = url
        self.token = token
        self.prefix = (os.getenv("RAG_STORAGE_PREFIX", "asuna:rag").strip().rstrip(":") or "asuna:rag")
        self._client = httpx.Client(timeout=30)

    def key(self, suffix: str) -> str:
        return f"{self.prefix}:{suffix}"

    def cmd(self, *args: str) -> Any:
        try:
            response = self._client.post(
                self.url,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
                json=list(args),
            )
        except Exception as exc:  # noqa: BLE001
            raise SharedStorageError(f"Shared storage request failed: {exc}") from exc
        if response.status_code >= 400:
            raise SharedStorageError(f"Shared storage returned HTTP {response.status_code}")
        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            raise SharedStorageError("Shared storage returned an invalid response.") from exc
        if isinstance(data, dict) and data.get("error"):
            raise SharedStorageError(f"Shared storage error: {data.get('error')}")
        return data.get("result") if isinstance(data, dict) else None


class RAGStore(LiteRAGStore):
    """Per-user RAG store backed by Upstash Redis so every Vercel instance sees the same library."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._redis = _UpstashClient()
        self._sync_lock = threading.RLock()
        self._loaded_rev: int | None = None
        self._current_user: str | None = None

    # ------------------------------------------------------------------ remote helpers
    def _rev_key(self, user_id: str) -> str:
        return self._redis.key(f"u:{_safe_user(user_id)}:rev")

    def _docs_key(self, user_id: str) -> str:
        return self._redis.key(f"u:{_safe_user(user_id)}:docs")

    def _doc_key(self, user_id: str, doc_id: str) -> str:
        return self._redis.key(f"u:{_safe_user(user_id)}:doc:{doc_id}")

    def _img_n_key(self, user_id: str, image_id: str) -> str:
        return self._redis.key(f"u:{_safe_user(user_id)}:img:{image_id}:n")

    def _img_part_key(self, user_id: str, image_id: str, index: int) -> str:
        return self._redis.key(f"u:{_safe_user(user_id)}:img:{image_id}:{index}")

    def _seeded_key(self, user_id: str) -> str:
        return self._redis.key(f"u:{_safe_user(user_id)}:seeded")

    def _sample_lock_key(self, user_id: str) -> str:
        return self._redis.key(f"u:{_safe_user(user_id)}:sample:lock")

    def _revision(self, user_id: str) -> int:
        raw = self._redis.cmd("GET", self._rev_key(user_id))
        try:
            return int(raw or 0)
        except (TypeError, ValueError):
            return 0

    def _load_all_chunks(self, user_id: str) -> list[dict[str, Any]]:
        ids = self._redis.cmd("SMEMBERS", self._docs_key(user_id)) or []
        if not ids:
            return []
        keys = [self._doc_key(user_id, str(doc_id)) for doc_id in sorted(str(i) for i in ids)]
        chunks: list[dict[str, Any]] = []
        batch_size = 10
        for start in range(0, len(keys), batch_size):
            batch_keys = keys[start : start + batch_size]
            raws = self._redis.cmd("MGET", *batch_keys)
            if not isinstance(raws, list):
                continue
            for raw in raws:
                if not raw:
                    continue
                try:
                    payload = json.loads(raw)
                except Exception:  # noqa: BLE001
                    logger.warning("Skipping a stored document with invalid JSON")
                    continue
                for item in payload.get("chunks") or []:
                    chunk = _deserialize_chunk(item)
                    if chunk:
                        chunk["user_id"] = user_id
                        chunks.append(chunk)
        return chunks

    def _sync(self, user_id: str, force: bool = False) -> None:
        with self._sync_lock:
            try:
                revision = self._revision(user_id)
                if not force and self._current_user == user_id and revision == self._loaded_rev:
                    return
            except SharedStorageError:
                raise
            chunks = self._load_all_chunks(user_id)
            with self._lock:
                self._chunks = chunks
                self._invalidate()
            self._loaded_rev = revision
            self._current_user = user_id

    def _enter(self, user_id: str | None) -> str:
        uid = str(user_id) if user_id is not None else (self._current_user or "local")
        self._sync(uid)
        return uid

    def _persist_document(self, user_id: str, doc_id: str, chunks: list[dict[str, Any]]) -> None:
        payload = json.dumps(
            {"chunks": [_serialize_chunk(chunk) for chunk in chunks]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self._redis.cmd("SET", self._doc_key(user_id, doc_id), payload)
        self._redis.cmd("SADD", self._docs_key(user_id), doc_id)
        self._redis.cmd("INCR", self._rev_key(user_id))
        with self._sync_lock:
            self._loaded_rev = None

    def _save_image(self, user_id: str, image_id: str, data: bytes) -> None:
        encoded = base64.b64encode(data).decode("ascii")
        parts = [encoded[i : i + IMAGE_PART_CHARS] for i in range(0, len(encoded), IMAGE_PART_CHARS)] or [""]
        for index, part in enumerate(parts):
            self._redis.cmd("SET", self._img_part_key(user_id, image_id, index), part)
        self._redis.cmd("SET", self._img_n_key(user_id, image_id), str(len(parts)))

    def _delete_image(self, user_id: str, image_id: str) -> None:
        keys = [self._img_n_key(user_id, image_id)]
        raw_count = self._redis.cmd("GET", self._img_n_key(user_id, image_id))
        try:
            count = int(raw_count or 0)
        except (TypeError, ValueError):
            count = 0
        keys.extend(self._img_part_key(user_id, image_id, index) for index in range(count))
        if keys:
            self._redis.cmd("DEL", *keys)

    # ------------------------------------------------------------------ public API
    def warmup(self) -> None:
        super().warmup()

    def get_image_bytes(self, image_id: str, user_id: str = "local") -> bytes | None:
        with self._sync_lock:
            raw_count = self._redis.cmd("GET", self._img_n_key(user_id, image_id))
            if not raw_count:
                return None
            try:
                count = int(raw_count)
            except (TypeError, ValueError):
                return None
            parts: list[str] = []
            for start in range(0, count, 4):
                batch = [
                    self._img_part_key(user_id, image_id, i)
                    for i in range(start, min(count, start + 4))
                ]
                values = self._redis.cmd("MGET", *batch)
                if not isinstance(values, list) or any(value is None for value in values):
                    return None
                parts.extend(str(value) for value in values)
            try:
                return base64.b64decode("".join(parts))
            except Exception:  # noqa: BLE001
                return None

    def document_count(self, user_id: str | None = None) -> int:
        with self._sync_lock:
            uid = self._enter(user_id)
            return super().document_count(uid)

    def list_documents(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._sync_lock:
            uid = self._enter(user_id)
            return super().list_documents(uid)

    def stats(self, user_id: str | None = None) -> dict[str, int]:
        with self._sync_lock:
            uid = self._enter(user_id)
            return super().stats(uid)

    def search(
        self,
        query: str,
        doc_ids: list[str] | None = None,
        user_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        with self._sync_lock:
            uid = self._enter(user_id)
            return super().search(query, doc_ids, uid)

    def suggestions(self, user_id: str | None = None) -> list[str]:
        with self._sync_lock:
            uid = self._enter(user_id)
            return super().suggestions(uid)

    def ensure_sample_document(self, user_id: str, filename: str, data: bytes) -> bool:
        with self._sync_lock:
            lock_key = self._sample_lock_key(user_id)
            acquired = self._redis.cmd("SET", lock_key, "1", "NX", "EX", "60")
            if acquired != "OK":
                # Another instance is seeding this user's sample. Wait briefly so this
                # instance sees the seeded library.
                deadline = time.time() + 20
                while time.time() < deadline:
                    if not self._redis.cmd("GET", lock_key):
                        break
                    time.sleep(0.3)
                self._sync(user_id, force=True)
                return False
            try:
                seeded_key = self._seeded_key(user_id)
                if self._redis.cmd("GET", seeded_key):
                    return False
                self._sync(user_id, force=True)
                if super().document_count(user_id) > 0:
                    self._redis.cmd("SET", seeded_key, "1")
                    return False
                self.ingest_pdf(filename, data, user_id)
                self._redis.cmd("SET", seeded_key, "1")
                return True
            finally:
                try:
                    self._redis.cmd("DEL", lock_key)
                except Exception:  # noqa: BLE001
                    pass

    def ingest_pdf(self, filename: str, data: bytes, user_id: str = "local") -> dict[str, Any]:
        with self._sync_lock:
            self._sync(user_id)
            result = super().ingest_pdf(filename, data, user_id)
            doc_id = str(result["id"])
            with self._lock:
                chunks = [
                    chunk for chunk in self._chunks
                    if chunk.get("doc_id") == doc_id
                    and str(chunk.get("user_id") or "local") == user_id
                ]
            for image_id in _chunk_image_ids(chunks, doc_id) - {doc_id}:
                image_path = self.data_dir / "uploads" / f"{image_id}.jpg"
                try:
                    if image_path.is_file():
                        self._save_image(user_id, image_id, image_path.read_bytes())
                except Exception:  # noqa: BLE001
                    logger.warning("Could not save extracted image %s to shared storage", image_id)
            self._persist_document(user_id, doc_id, chunks)
            logger.info("Shared store saved %s for user %s (%s passages)", filename, _safe_user(user_id), len(chunks))
            return result

    def ingest_image(
        self,
        filename: str,
        data: bytes,
        description: str | None = None,
        user_id: str = "local",
    ) -> dict[str, Any]:
        with self._sync_lock:
            self._sync(user_id)
            result = super().ingest_image(filename, data, description, user_id)
            doc_id = str(result["id"])
            with self._lock:
                chunks = [
                    chunk for chunk in self._chunks
                    if chunk.get("doc_id") == doc_id
                    and str(chunk.get("user_id") or "local") == user_id
                ]
            image_bytes: bytes | None = None
            image_path = self.data_dir / "uploads" / f"{doc_id}.jpg"
            try:
                if image_path.is_file():
                    image_bytes = image_path.read_bytes()
            except Exception:  # noqa: BLE001
                logger.warning("Could not read the normalized image for %s", doc_id)
            if image_bytes:
                self._save_image(user_id, doc_id, image_bytes)
            self._persist_document(user_id, doc_id, chunks)
            logger.info("Shared store saved image %s for user %s", filename, _safe_user(user_id))
            return result

    def delete_document(self, doc_id: str, user_id: str = "local") -> bool:
        with self._sync_lock:
            self._sync(user_id)
            with self._lock:
                chunks = [
                    chunk for chunk in self._chunks
                    if chunk.get("doc_id") == doc_id
                    and str(chunk.get("user_id") or "local") == user_id
                ]
            if not chunks:
                return False
            image_ids = _chunk_image_ids(chunks, doc_id)
            removed_local = super().delete_document(doc_id, user_id)
            for image_id in image_ids:
                try:
                    self._delete_image(user_id, image_id)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not delete shared image %s", image_id)
            self._redis.cmd("DEL", self._doc_key(user_id, doc_id))
            member_removed = self._redis.cmd("SREM", self._docs_key(user_id), doc_id)
            self._redis.cmd("INCR", self._rev_key(user_id))
            with self._sync_lock:
                self._loaded_rev = None
            logger.info("Deleted document %s from shared store for user %s", doc_id, _safe_user(user_id))
            return bool(removed_local or member_removed)


__all__ = ["RAGStore", "SharedStorageError", "EMBEDDING_MODEL"]
