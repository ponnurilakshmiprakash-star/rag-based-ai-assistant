from __future__ import annotations

import contextlib
import fnmatch
import json
import os
import re
import tempfile
import unittest
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_SECRET = "asuna-isolation-test-secret-key-32-bytes"

# Force an offline, in-memory environment before the app modules load.
# Empty values also stop python-dotenv from filling these from .env.
for _name in (
    "LLM_API_KEY",
    "OPENAI_API_KEY",
    "ARK_API_KEY",
    "LLM_BASE_URL",
    "OPENAI_BASE_URL",
    "LLM_VISION",
    "EMBEDDING_API_KEY",
    "UPSTASH_REDIS_REST_URL",
    "UPSTASH_REDIS_REST_TOKEN",
    "KV_REST_API_URL",
    "KV_REST_API_TOKEN",
    "BASIC_AUTH_USER",
    "BASIC_AUTH_PASSWORD",
):
    os.environ[_name] = ""
os.environ["AUTH_SECRET"] = TEST_SECRET
os.environ["LLM_MODEL"] = ""
os.environ["DAILY_MESSAGE_LIMIT"] = "1000"
for _name in ("VERCEL", "VERCEL_ENV", "ENV", "ENVIRONMENT", "APP_ENV"):
    os.environ.pop(_name, None)

from fastapi.testclient import TestClient  # noqa: E402

from app import auth as auth_module  # noqa: E402
from app import main as main_module  # noqa: E402
from app.config import settings as base_settings  # noqa: E402
from app.rag import store_lite as store_lite_module  # noqa: E402
from app.rag.assistant import RAGAssistant  # noqa: E402
from app.rag.store_lite import RAGStore as LiteRAGStore  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ALICE_ID = "alice-user-0001"
BOB_ID = "bob-user-0002"
CHARLIE_ID = "charlie-user-0003"

ALICE_PDF = FIXTURES / "alice-report.pdf"
BOB_PDF = FIXTURES / "bob-report.pdf"


@contextlib.asynccontextmanager
async def _noop_lifespan(_app):
    yield


class _DeterministicEmbeddings(Embeddings):
    """Offline embeddings for Chroma tests (no ONNX download or API calls)."""

    DIM = 32

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.DIM
        for word in re.findall(r"[a-z0-9]+", (text or "").lower()):
            vector[zlib.crc32(word.encode("utf-8")) % self.DIM] += 1.0
        if not any(vector):
            vector[0] = 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class _FakeRedis:
    """Minimal in-memory Upstash client for testing the shared store offline."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.sets: dict[str, set[str]] = {}

    def key(self, suffix: str) -> str:
        return f"asuna:rag:{suffix}"

    def cmd(self, *args: str):
        if not args:
            return None
        op = args[0].upper()
        if op == "GET":
            return self.data.get(args[1])
        if op == "SET":
            key, value = args[1], str(args[2])
            flags = [part.upper() for part in args[3:]]
            if "NX" in flags and (key in self.data or key in self.sets):
                return None
            self.data[key] = value
            return "OK"
        if op == "DEL":
            removed = 0
            for key in args[1:]:
                if key in self.data:
                    del self.data[key]
                    removed += 1
                if key in self.sets:
                    del self.sets[key]
                    removed += 1
            return removed
        if op == "INCR":
            try:
                value = int(self.data.get(args[1], "0")) + 1
            except ValueError:
                value = 1
            self.data[args[1]] = str(value)
            return value
        if op == "SADD":
            bucket = self.sets.setdefault(args[1], set())
            before = len(bucket)
            bucket.update(args[2:])
            return len(bucket) - before
        if op == "SREM":
            bucket = self.sets.setdefault(args[1], set())
            before = len(bucket)
            bucket.difference_update(args[2:])
            return before - len(bucket)
        if op == "SMEMBERS":
            return sorted(self.sets.get(args[1], set()))
        if op == "MGET":
            return [self.data.get(key) for key in args[1:]]
        if op == "KEYS":
            pattern = args[1]
            keys = set(self.data) | set(self.sets)
            return sorted(key for key in keys if fnmatch.fnmatch(key, pattern))
        raise AssertionError(f"FakeRedis does not support {args!r}")


class UserIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="asuna-isolation-test-", ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)

        self.settings = replace(
            base_settings,
            data_dir=Path(self.tmp.name),
            llm_api_key="",
            llm_base_url="",
            llm_model="",
            llm_vision=False,
            llm_transcribe_model="",
        )

        # Keep every test offline and independent of .env or shared storage.
        self._saved_dense_possible = store_lite_module._dense_possible
        store_lite_module._dense_possible = False
        self.addCleanup(setattr, store_lite_module, "_dense_possible", self._saved_dense_possible)

        self.store = LiteRAGStore(self.settings)
        self.store._emb_key = ""
        self.assistant = RAGAssistant(self.settings)

        self._saved_store = main_module.store
        self._saved_assistant = main_module.assistant
        self._saved_sample = main_module.SAMPLE_PDF
        main_module.store = self.store
        main_module.assistant = self.assistant
        main_module.SAMPLE_PDF = Path(self.tmp.name) / "no-auto-sample.pdf"
        self.addCleanup(setattr, main_module, "SAMPLE_PDF", self._saved_sample)
        self.addCleanup(setattr, main_module, "assistant", self._saved_assistant)
        self.addCleanup(setattr, main_module, "store", self._saved_store)

        self._saved_secret = auth_module.AUTH_SECRET
        self._saved_upstash_url = auth_module.UPSTASH_URL
        self._saved_upstash_token = auth_module.UPSTASH_TOKEN
        self._saved_daily_limit = auth_module.DAILY_LIMIT
        auth_module.AUTH_SECRET = TEST_SECRET
        auth_module.UPSTASH_URL = ""
        auth_module.UPSTASH_TOKEN = ""
        auth_module.DAILY_LIMIT = 1000
        auth_module._mem_rate_limits.clear()
        self.addCleanup(setattr, auth_module, "AUTH_SECRET", self._saved_secret)
        self.addCleanup(setattr, auth_module, "UPSTASH_URL", self._saved_upstash_url)
        self.addCleanup(setattr, auth_module, "UPSTASH_TOKEN", self._saved_upstash_token)
        self.addCleanup(setattr, auth_module, "DAILY_LIMIT", self._saved_daily_limit)

        original_lifespan = main_module.app.router.lifespan_context
        main_module.app.router.lifespan_context = _noop_lifespan
        self.addCleanup(setattr, main_module.app.router, "lifespan_context", original_lifespan)

        self.client = TestClient(main_module.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

        self.alice_token = auth_module.issue_token("alice_test", ALICE_ID)
        self.bob_token = auth_module.issue_token("bob_test", BOB_ID)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _headers(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def _upload(self, token: str, pdf: Path) -> dict[str, Any]:
        response = self.client.post(
            "/api/documents",
            headers=self._headers(token),
            files={"files": (pdf.name, pdf.read_bytes(), "application/pdf")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        documents = response.json()["documents"]
        self.assertEqual(len(documents), 1)
        return documents[0]

    def _documents(self, token: str) -> list[dict[str, Any]]:
        response = self.client.get("/api/documents", headers=self._headers(token))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["documents"]

    def _chat(self, token: str, question: str, doc_ids: list[str] | None = None) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"question": question, "mode": "balanced", "history": []}
        if doc_ids is not None:
            payload["doc_ids"] = doc_ids
        response = self.client.post("/api/chat", headers=self._headers(token), json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        events: list[dict[str, Any]] = []
        for line in response.text.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
        return events

    def _meta(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        for event in events:
            if event.get("type") == "meta":
                return event
        self.fail(f"No meta event in chat stream: {events!r}")

    def _assert_meta_private(
        self,
        token: str,
        question: str,
        owner_doc: dict[str, Any],
        other_doc: dict[str, Any],
        *,
        doc_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        events = self._chat(token, question, doc_ids=doc_ids)
        meta = self._meta(events)
        serialized = json.dumps(meta)
        self.assertNotIn(other_doc["id"], serialized)
        self.assertNotIn(other_doc["filename"], serialized)
        for source in meta.get("sources", []):
            self.assertEqual(source["doc_id"], owner_doc["id"])
            self.assertEqual(source["filename"], owner_doc["filename"])
            for url in source.get("image_urls", []):
                self.assertIn(owner_doc["id"], url)
                self.assertNotIn(other_doc["id"], url)
        return meta

    # ------------------------------------------------------------------ tests
    def test_documents_and_library_counts_are_private(self) -> None:
        alice_doc = self._upload(self.alice_token, ALICE_PDF)
        bob_doc = self._upload(self.bob_token, BOB_PDF)
        self.assertNotEqual(alice_doc["id"], bob_doc["id"])

        alice_docs = self._documents(self.alice_token)
        bob_docs = self._documents(self.bob_token)
        self.assertEqual([doc["filename"] for doc in alice_docs], ["alice-report.pdf"])
        self.assertEqual([doc["filename"] for doc in bob_docs], ["bob-report.pdf"])
        self.assertEqual([doc["id"] for doc in alice_docs], [alice_doc["id"]])
        self.assertEqual([doc["id"] for doc in bob_docs], [bob_doc["id"]])

        # Status requires login and returns only the caller's counts.
        self.assertEqual(self.client.get("/api/status").status_code, 401)
        for token, doc_id in ((self.alice_token, alice_doc["id"]), (self.bob_token, bob_doc["id"])):
            status = self.client.get("/api/status", headers=self._headers(token))
            self.assertEqual(status.status_code, 200, status.text)
            body = status.json()
            self.assertEqual(body["documents"], 1)
            self.assertEqual(body["chunks"], 2)
            self.assertEqual(body["pages"], 2)

        # Suggestions derive only from the caller's own library.
        alice_suggestions = " ".join(
            self.client.get("/api/suggestions", headers=self._headers(self.alice_token)).json()["suggestions"]
        ).lower()
        bob_suggestions = " ".join(
            self.client.get("/api/suggestions", headers=self._headers(self.bob_token)).json()["suggestions"]
        ).lower()
        self.assertIn("alice", alice_suggestions)
        self.assertNotIn("bob", alice_suggestions)
        self.assertIn("bob", bob_suggestions)
        self.assertNotIn("alice", bob_suggestions)

        # Another user cannot delete the document.
        denied = self.client.delete(
            f"/api/documents/{alice_doc['id']}",
            headers=self._headers(self.bob_token),
        )
        self.assertEqual(denied.status_code, 404)
        self.assertEqual([doc["id"] for doc in self._documents(self.alice_token)], [alice_doc["id"]])
        self.assertEqual([doc["id"] for doc in self._documents(self.bob_token)], [bob_doc["id"]])

        # The owner can delete it, and the other library is untouched.
        deleted = self.client.delete(
            f"/api/documents/{alice_doc['id']}",
            headers=self._headers(self.alice_token),
        )
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(self._documents(self.alice_token), [])
        self.assertEqual([doc["id"] for doc in self._documents(self.bob_token)], [bob_doc["id"]])
        self.assertEqual(
            self.client.get("/api/status", headers=self._headers(self.bob_token)).json()["documents"],
            1,
        )

    def test_pdf_page_images_are_private(self) -> None:
        alice_doc = self._upload(self.alice_token, ALICE_PDF)
        bob_doc = self._upload(self.bob_token, BOB_PDF)
        alice_images = [
            f"/api/images/{alice_doc['id']}-p1-1",
            f"/api/images/{alice_doc['id']}-p2-1",
        ]
        bob_images = [
            f"/api/images/{bob_doc['id']}-p1-1",
            f"/api/images/{bob_doc['id']}-p2-1",
        ]
        self.assertEqual(self._documents(self.alice_token)[0]["image_url"], alice_images[0])
        self.assertEqual(self._documents(self.bob_token)[0]["image_url"], bob_images[0])

        # Unauthenticated page-image requests are rejected.
        self.assertEqual(self.client.get(alice_images[0]).status_code, 401)

        # Each owner reads both of its own embedded page images.
        for url in alice_images:
            own = self.client.get(url, headers=self._headers(self.alice_token))
            self.assertEqual(own.status_code, 200, url)
            self.assertTrue(own.content.startswith(b"\xff\xd8"), "page image should be JPEG")
        for url in bob_images:
            own = self.client.get(url, headers=self._headers(self.bob_token))
            self.assertEqual(own.status_code, 200, url)
            self.assertTrue(own.content.startswith(b"\xff\xd8"), "page image should be JPEG")

        # Neither owner can read the other owner's embedded page images.
        for url in bob_images:
            self.assertEqual(
                self.client.get(url, headers=self._headers(self.alice_token)).status_code,
                404,
                url,
            )
        for url in alice_images:
            self.assertEqual(
                self.client.get(url, headers=self._headers(self.bob_token)).status_code,
                404,
                url,
            )

        # Cross-user deletion is blocked and leaves the owner's images intact.
        denied = self.client.delete(
            f"/api/documents/{bob_doc['id']}",
            headers=self._headers(self.alice_token),
        )
        self.assertEqual(denied.status_code, 404)
        self.assertEqual(
            self.client.get(bob_images[0], headers=self._headers(self.bob_token)).status_code,
            200,
        )

        # The owner's delete removes only that user's page images.
        deleted = self.client.delete(
            f"/api/documents/{alice_doc['id']}",
            headers=self._headers(self.alice_token),
        )
        self.assertEqual(deleted.status_code, 200, deleted.text)
        for url in alice_images:
            self.assertEqual(
                self.client.get(url, headers=self._headers(self.alice_token)).status_code,
                404,
                url,
            )
        for url in bob_images:
            self.assertEqual(
                self.client.get(url, headers=self._headers(self.bob_token)).status_code,
                200,
                url,
            )

    def test_search_returns_only_callers_documents(self) -> None:
        alice_doc = self._upload(self.alice_token, ALICE_PDF)
        bob_doc = self._upload(self.bob_token, BOB_PDF)

        alice_sources, _, alice_stats = self.store.search("Zanzibar beacon coral tide", None, ALICE_ID)
        self.assertEqual({source["doc_id"] for source in alice_sources}, {alice_doc["id"]})
        self.assertEqual(alice_stats["docs_searched"], 1)
        self.assertEqual(alice_stats["chunks_searched"], 2)

        bob_sources, _, bob_stats = self.store.search("Kestrel compass harbor moon", None, BOB_ID)
        self.assertEqual({source["doc_id"] for source in bob_sources}, {bob_doc["id"]})
        self.assertEqual(bob_stats["docs_searched"], 1)
        self.assertEqual(bob_stats["chunks_searched"], 2)

        # A query about the other user's terms must never return the other user's document.
        alice_cross, _, _ = self.store.search("Kestrel compass", None, ALICE_ID)
        self.assertTrue(all(source["doc_id"] == alice_doc["id"] for source in alice_cross))
        bob_cross, _, _ = self.store.search("Zanzibar beacon", None, BOB_ID)
        self.assertTrue(all(source["doc_id"] == bob_doc["id"] for source in bob_cross))

        # A caller cannot reach another document by passing its id in the attachment filter.
        blocked, _, blocked_stats = self.store.search("Zanzibar beacon", [bob_doc["id"]], ALICE_ID)
        self.assertEqual(blocked, [])
        self.assertEqual(blocked_stats["chunks_searched"], 0)
        blocked, _, blocked_stats = self.store.search("Kestrel compass", [alice_doc["id"]], BOB_ID)
        self.assertEqual(blocked, [])
        self.assertEqual(blocked_stats["chunks_searched"], 0)

        # A third user with no documents searches an empty library.
        charlie_sources, _, charlie_stats = self.store.search("Zanzibar beacon", None, CHARLIE_ID)
        self.assertEqual(charlie_sources, [])
        self.assertEqual(charlie_stats["chunks_searched"], 0)
        self.assertEqual(charlie_stats["docs_searched"], 0)

    def test_chat_sources_and_images_are_private(self) -> None:
        alice_doc = self._upload(self.alice_token, ALICE_PDF)
        bob_doc = self._upload(self.bob_token, BOB_PDF)

        # Alice's chat uses only Alice's PDF and shows both of its page images.
        alice_meta = self._assert_meta_private(
            self.alice_token,
            "What does the Alice report say about the Zanzibar beacon and coral tide?",
            alice_doc,
            bob_doc,
        )
        self.assertEqual(alice_meta["stats"]["docs_searched"], 1)
        self.assertEqual(alice_meta["stats"]["chunks_searched"], 2)
        self.assertEqual({source["page"] for source in alice_meta["sources"]}, {1, 2})
        alice_image_urls = {
            url for source in alice_meta["sources"] for url in source.get("image_urls", [])
        }
        self.assertEqual(
            alice_image_urls,
            {
                f"/api/images/{alice_doc['id']}-p1-1",
                f"/api/images/{alice_doc['id']}-p2-1",
            },
        )

        # Bob asking about Alice's topic still gets only Bob's PDF and page images.
        bob_cross_meta = self._assert_meta_private(
            self.bob_token,
            "What does the Alice report say about the Zanzibar beacon and coral tide?",
            bob_doc,
            alice_doc,
        )
        self.assertEqual(bob_cross_meta["stats"]["docs_searched"], 1)
        self.assertEqual(bob_cross_meta["stats"]["chunks_searched"], 2)
        bob_cross_images = {
            url for source in bob_cross_meta["sources"] for url in source.get("image_urls", [])
        }
        self.assertTrue(bob_cross_images)
        self.assertTrue(all(bob_doc["id"] in url for url in bob_cross_images))

        # A caller cannot force another user's document via chat doc_ids.
        bob_blocked_meta = self._assert_meta_private(
            self.bob_token,
            "What does the Alice report say about the Zanzibar beacon?",
            bob_doc,
            alice_doc,
            doc_ids=[alice_doc["id"]],
        )
        self.assertEqual(bob_blocked_meta["sources"], [])
        self.assertEqual(bob_blocked_meta["stats"]["chunks_searched"], 0)
        self.assertEqual(bob_blocked_meta["stats"]["docs_searched"], 0)

        alice_blocked_meta = self._assert_meta_private(
            self.alice_token,
            "What does the Bob harbor report say about the Kestrel compass?",
            alice_doc,
            bob_doc,
            doc_ids=[bob_doc["id"]],
        )
        self.assertEqual(alice_blocked_meta["sources"], [])
        self.assertEqual(alice_blocked_meta["stats"]["chunks_searched"], 0)
        self.assertEqual(alice_blocked_meta["stats"]["docs_searched"], 0)

    def test_chroma_store_documents_page_images_and_search_are_private(self) -> None:
        try:
            from app.rag import store_chroma
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"Chroma store is not available: {exc}")

        original_embeddings = store_chroma.LocalEmbeddings
        store_chroma.LocalEmbeddings = _DeterministicEmbeddings
        self.addCleanup(setattr, store_chroma, "LocalEmbeddings", original_embeddings)

        chroma = store_chroma.RAGStore(self.settings)
        alice_doc = chroma.ingest_pdf("alice-report.pdf", ALICE_PDF.read_bytes(), ALICE_ID)
        bob_doc = chroma.ingest_pdf("bob-report.pdf", BOB_PDF.read_bytes(), BOB_ID)
        alice_id, bob_id = alice_doc["id"], bob_doc["id"]
        self.assertNotEqual(alice_id, bob_id)

        # Lists and counts only include the caller's documents.
        alice_docs = chroma.list_documents(ALICE_ID)
        bob_docs = chroma.list_documents(BOB_ID)
        self.assertEqual([doc["id"] for doc in alice_docs], [alice_id])
        self.assertEqual([doc["id"] for doc in bob_docs], [bob_id])
        self.assertEqual(alice_docs[0]["image_url"], f"/api/images/{alice_id}-p1-1")
        self.assertEqual(bob_docs[0]["image_url"], f"/api/images/{bob_id}-p1-1")
        self.assertEqual(chroma.stats(ALICE_ID), {"documents": 1, "chunks": 2, "pages": 2})
        self.assertEqual(chroma.stats(BOB_ID), {"documents": 1, "chunks": 2, "pages": 2})
        self.assertEqual(chroma.stats(CHARLIE_ID), {"documents": 0, "chunks": 0, "pages": 0})

        # Embedded page images are readable only by their owner.
        alice_images = [f"{alice_id}-p1-1", f"{alice_id}-p2-1"]
        bob_images = [f"{bob_id}-p1-1", f"{bob_id}-p2-1"]
        for image_id in alice_images:
            own = chroma.get_image_bytes(image_id, ALICE_ID)
            self.assertTrue(own and own.startswith(b"\xff\xd8"), image_id)
            self.assertIsNone(chroma.get_image_bytes(image_id, BOB_ID), image_id)
            self.assertIsNone(chroma.get_image_bytes(image_id, CHARLIE_ID), image_id)
        for image_id in bob_images:
            own = chroma.get_image_bytes(image_id, BOB_ID)
            self.assertTrue(own and own.startswith(b"\xff\xd8"), image_id)
            self.assertIsNone(chroma.get_image_bytes(image_id, ALICE_ID), image_id)

        # Dense and keyword retrieval return only the caller's documents.
        alice_sources, _, alice_stats = chroma.search("Zanzibar beacon coral tide", None, ALICE_ID)
        self.assertTrue(alice_sources)
        self.assertEqual({source["doc_id"] for source in alice_sources}, {alice_id})
        self.assertEqual(alice_stats["docs_searched"], 1)
        self.assertEqual(alice_stats["chunks_searched"], 2)
        bob_sources, _, bob_stats = chroma.search("Kestrel compass harbor moon", None, BOB_ID)
        self.assertTrue(bob_sources)
        self.assertEqual({source["doc_id"] for source in bob_sources}, {bob_id})
        self.assertEqual(bob_stats["docs_searched"], 1)
        self.assertEqual(bob_stats["chunks_searched"], 2)

        alice_cross, _, _ = chroma.search("Kestrel compass", None, ALICE_ID)
        self.assertTrue(all(source["doc_id"] == alice_id for source in alice_cross))
        bob_cross, _, _ = chroma.search("Zanzibar beacon", None, BOB_ID)
        self.assertTrue(all(source["doc_id"] == bob_id for source in bob_cross))

        # A caller cannot reach another document by passing its id in the filter.
        blocked, _, blocked_stats = chroma.search("Zanzibar beacon", [bob_id], ALICE_ID)
        self.assertEqual(blocked, [])
        self.assertEqual(blocked_stats["chunks_searched"], 0)
        blocked, _, blocked_stats = chroma.search("Kestrel compass", [alice_id], BOB_ID)
        self.assertEqual(blocked, [])
        self.assertEqual(blocked_stats["chunks_searched"], 0)

        # Cross-user delete fails; owner delete removes only that user's page images.
        self.assertFalse(chroma.delete_document(alice_id, BOB_ID))
        self.assertIsNotNone(chroma.get_image_bytes(alice_images[0], ALICE_ID))
        self.assertTrue(chroma.delete_document(alice_id, ALICE_ID))
        for image_id in alice_images:
            self.assertIsNone(chroma.get_image_bytes(image_id, ALICE_ID), image_id)
        self.assertEqual([doc["id"] for doc in chroma.list_documents(ALICE_ID)], [])
        self.assertEqual([doc["id"] for doc in chroma.list_documents(BOB_ID)], [bob_id])
        for image_id in bob_images:
            self.assertIsNotNone(chroma.get_image_bytes(image_id, BOB_ID), image_id)

    def test_shared_store_namespaces_documents_images_and_search(self) -> None:
        from app.rag import store_remote

        fake = _FakeRedis()
        original_client = store_remote._UpstashClient
        store_remote._UpstashClient = lambda: fake
        self.addCleanup(setattr, store_remote, "_UpstashClient", original_client)

        remote = store_remote.RAGStore(self.settings)
        alice_doc = remote.ingest_pdf("alice-report.pdf", ALICE_PDF.read_bytes(), ALICE_ID)
        bob_doc = remote.ingest_pdf("bob-report.pdf", BOB_PDF.read_bytes(), BOB_ID)
        alice_id, bob_id = alice_doc["id"], bob_doc["id"]
        self.assertNotEqual(alice_id, bob_id)

        # Lists and counts only include the caller's documents.
        self.assertEqual([doc["id"] for doc in remote.list_documents(ALICE_ID)], [alice_id])
        self.assertEqual([doc["id"] for doc in remote.list_documents(BOB_ID)], [bob_id])
        self.assertEqual(remote.stats(ALICE_ID), {"documents": 1, "chunks": 2, "pages": 2})
        self.assertEqual(remote.stats(BOB_ID), {"documents": 1, "chunks": 2, "pages": 2})
        self.assertEqual(remote.stats(CHARLIE_ID), {"documents": 0, "chunks": 0, "pages": 0})

        # Embedded page images are readable only by their owner.
        alice_image = f"{alice_id}-p1-1"
        bob_image = f"{bob_id}-p1-1"
        own_alice = remote.get_image_bytes(alice_image, ALICE_ID)
        own_bob = remote.get_image_bytes(bob_image, BOB_ID)
        self.assertTrue(own_alice and own_alice.startswith(b"\xff\xd8"))
        self.assertTrue(own_bob and own_bob.startswith(b"\xff\xd8"))
        self.assertIsNone(remote.get_image_bytes(alice_image, BOB_ID))
        self.assertIsNone(remote.get_image_bytes(bob_image, ALICE_ID))

        # Search is scoped to the caller, including explicit doc_ids filters.
        alice_sources, _, alice_stats = remote.search("Zanzibar beacon", None, ALICE_ID)
        self.assertTrue(alice_sources)
        self.assertTrue(all(source["doc_id"] == alice_id for source in alice_sources))
        self.assertEqual(alice_stats["docs_searched"], 1)
        self.assertEqual(alice_stats["chunks_searched"], 2)
        bob_cross, _, _ = remote.search("Zanzibar beacon", None, BOB_ID)
        self.assertTrue(all(source["doc_id"] == bob_id for source in bob_cross))
        blocked, _, blocked_stats = remote.search("Zanzibar beacon", [bob_id], ALICE_ID)
        self.assertEqual(blocked, [])
        self.assertEqual(blocked_stats["chunks_searched"], 0)

        # Sample seeding is per user and never appears in another library.
        sample = (ROOT / "sample_docs" / "the-quiet-hours.pdf").read_bytes()
        self.assertTrue(remote.ensure_sample_document(CHARLIE_ID, "the-quiet-hours.pdf", sample))
        self.assertFalse(remote.ensure_sample_document(CHARLIE_ID, "the-quiet-hours.pdf", sample))
        self.assertEqual(
            [doc["filename"] for doc in remote.list_documents(CHARLIE_ID)],
            ["the-quiet-hours.pdf"],
        )
        self.assertEqual([doc["id"] for doc in remote.list_documents(ALICE_ID)], [alice_id])
        self.assertEqual([doc["id"] for doc in remote.list_documents(BOB_ID)], [bob_id])

        # Cross-user delete fails; owner delete removes only that user's keys/images.
        self.assertFalse(remote.delete_document(alice_id, BOB_ID))
        self.assertIsNotNone(remote.get_image_bytes(alice_image, ALICE_ID))
        self.assertTrue(remote.delete_document(alice_id, ALICE_ID))
        self.assertIsNone(remote.get_image_bytes(alice_image, ALICE_ID))
        self.assertEqual([doc["id"] for doc in remote.list_documents(BOB_ID)], [bob_id])
        self.assertTrue(remote.get_image_bytes(bob_image, BOB_ID))

        # Shared Redis keys are namespaced per user and never mix document/image ids.
        keys = sorted(set(fake.data) | set(fake.sets))
        self.assertTrue(keys)
        self.assertTrue(all(key.startswith("asuna:rag:u:") for key in keys), keys)
        alice_keys = [key for key in keys if f":u:{ALICE_ID}:" in key]
        bob_keys = [key for key in keys if f":u:{BOB_ID}:" in key]
        self.assertTrue(alice_keys and bob_keys)
        self.assertTrue(all(bob_id not in key for key in alice_keys), alice_keys)
        self.assertTrue(all(alice_id not in key for key in bob_keys), bob_keys)


if __name__ == "__main__":
    unittest.main()
