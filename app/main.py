from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import ROOT_DIR, settings
from .auth import AUTH_SECRET, _require_secret, authenticate, check_auth_rate_limit, check_rate_limit, create_user, is_production, issue_token, require_user, upstash_configured
from .rag.assistant import RAGAssistant
from .rag.store import IngestError, RAGStore

logger = logging.getLogger("asuna")

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_PDF = ROOT_DIR / "sample_docs" / "the-quiet-hours.pdf"
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

store: RAGStore | None = None
assistant: RAGAssistant | None = None


def get_store() -> RAGStore:
    if store is None:  # pragma: no cover - only before startup
        raise RuntimeError("The document store is not ready yet.")
    return store


def get_assistant() -> RAGAssistant:
    if assistant is None:  # pragma: no cover - only before startup
        raise RuntimeError("The assistant is not ready yet.")
    return assistant


@asynccontextmanager
async def lifespan(_: FastAPI):
    global store, assistant
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if is_production() and not AUTH_SECRET:
        raise RuntimeError("AUTH_SECRET is required in production. Set it in the environment.")
    if is_production() and not upstash_configured():
        raise RuntimeError("UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN are required in production.")
    if is_production() and not settings.llm_configured:
        raise RuntimeError("LLM_API_KEY and LLM_MODEL are required in production. Set them in the environment.")
    if not settings.llm_configured:
        logger.warning(
            "Answer model is not configured (LLM_API_KEY/LLM_MODEL missing). "
            "Answers will use the extractive preview fallback."
        )
    store = RAGStore(settings)
    assistant = RAGAssistant(settings)
    try:
        await run_in_threadpool(store.warmup)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Embedding warm-up failed: %s", exc)
    logger.info(
        "Asuna ready | answer model: %s | provider: %s",
        settings.display_model,
        settings.provider,
    )
    yield


application = FastAPI(
    title="Asuna",
    description="A grounded reading desk for PDFs: hybrid retrieval, cited answers, visible evidence.",
    version="1.0.0",
    lifespan=lifespan,
)
# Standard entry point for `uvicorn app.main:app`.
app = application

# Optional basic auth: set BASIC_AUTH_USER and BASIC_AUTH_PASSWORD in .env.
_BASIC_USER = os.getenv("BASIC_AUTH_USER", "").strip()
_BASIC_PASSWORD = os.getenv("BASIC_AUTH_PASSWORD", "").strip()


@application.middleware("http")
async def basic_auth_middleware(request: Request, call_next):
    if request.url.path == "/api/health":
        return await call_next(request)
    if _BASIC_USER and _BASIC_PASSWORD:
        header = request.headers.get("authorization", "")
        if header.startswith("Basic "):
            try:
                decoded = base64.b64decode(header[6:]).decode("utf-8")
                user, password = decoded.split(":", 1)
            except Exception:  # noqa: BLE001
                user = password = ""
            if secrets.compare_digest(user, _BASIC_USER) and secrets.compare_digest(password, _BASIC_PASSWORD):
                return await call_next(request)
        return JSONResponse(
            {"detail": "Unauthorized"},
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="Asuna"'},
        )
    return await call_next(request)


# --------------------------------------------------------------------- schemas
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(default="", max_length=12000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["concise", "balanced", "deep"] = "balanced"
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    doc_ids: list[str] | None = Field(default=None, max_length=100)


class AuthRequest(BaseModel):
    username: str = Field(min_length=3, max_length=40)
    password: str = Field(min_length=6, max_length=128)


# --------------------------------------------------------------------- helpers
def sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def cited_ids(answer: str, max_source: int) -> list[int]:
    cited: set[int] = set()
    for match in CITE_RE.finditer(answer or ""):
        for piece in re.split(r"\s*,\s*", match.group(1)):
            if piece.isdigit():
                number = int(piece)
                if 1 <= number <= max_source:
                    cited.add(number)
    return sorted(cited)


def friendly_llm_error(error: Exception) -> str:
    text = str(error)
    lowered = text.lower()
    if any(token in lowered for token in ("401", "invalid api key", "incorrect api key", "authentication", "unauthorized")):
        return "The answer model rejected the API key. Check LLM_API_KEY in .env, then restart the server. Showing an extractive preview instead."
    if "404" in lowered or ("model" in lowered and "not found" in lowered):
        return "The configured model was not found. Check LLM_MODEL and LLM_BASE_URL in .env. Showing an extractive preview instead."
    if any(token in lowered for token in ("429", "rate limit", "quota", "insufficient")):
        return "The answer model is rate-limited or out of quota right now. Showing an extractive preview instead."
    if any(token in lowered for token in ("timeout", "timed out", "connection", "connect", "network", "dns")):
        return "The answer model could not be reached. Check your connection and LLM_BASE_URL. Showing an extractive preview instead."
    return "The answer model failed. Showing an extractive preview instead."


async def stream_words(text: str) -> AsyncIterator[str]:
    for piece in re.findall(r"\S+\s*", text):
        await asyncio.sleep(0.008)
        yield piece


async def ensure_user_sample(rag_store: RAGStore, user_id: str) -> None:
    """Add the bundled guide once to a user's private library."""
    if not SAMPLE_PDF.is_file():
        return
    try:
        await run_in_threadpool(
            rag_store.ensure_sample_document,
            user_id,
            SAMPLE_PDF.name,
            SAMPLE_PDF.read_bytes(),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Auto-loading sample document failed for %s: %s", user_id, exc)


# ---------------------------------------------------------------------- routes
@application.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@application.get("/api/health/deep")
async def deep_health() -> dict[str, Any]:
    """Probe the LLM and embedding backends and report their status."""
    rag_store = get_store()
    rag_assistant = get_assistant()
    result: dict[str, Any] = {"status": "ok", "llm": None, "embedding": None}

    try:
        embedding = await run_in_threadpool(rag_store.health_check)
    except Exception as exc:  # noqa: BLE001
        embedding = {"dense": "error", "reason": str(exc)[:200]}
    result["embedding"] = embedding
    if embedding.get("dense") not in ("ok", "not_configured"):
        result["status"] = "degraded"

    if not rag_assistant.configured:
        result["llm"] = {"status": "not_configured", "reason": None}
    else:
        try:
            import httpx

            url = settings.llm_base_url.rstrip("/") + "/chat/completions"
            headers = {
                "Authorization": f"Bearer {settings.llm_api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": settings.llm_model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                result["llm"] = {"status": "error", "reason": f"HTTP {resp.status_code}"}
                result["status"] = "degraded"
            else:
                result["llm"] = {"status": "ok", "reason": None}
        except Exception as exc:  # noqa: BLE001
            result["llm"] = {"status": "error", "reason": str(exc)[:200]}
            result["status"] = "degraded"

    return result


@application.get("/api/status")
async def status(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    rag_store = get_store()
    rag_assistant = get_assistant()
    await ensure_user_sample(rag_store, user["id"])
    counts = await run_in_threadpool(rag_store.stats, user["id"])
    embedding_model = rag_store.embedding_model
    dense_enabled = rag_store.dense_enabled
    return {
        "app": "Asuna",
        "llm": {
            "configured": rag_assistant.configured,
            "model": settings.llm_model if rag_assistant.configured else None,
            "provider": settings.provider,
            "vision": settings.llm_vision,
        },
        "embedding_model": embedding_model,
        "dense_enabled": dense_enabled,
        "dense_disabled_reason": rag_store.dense_disabled_reason,
        "documents": counts["documents"],
        "chunks": counts["chunks"],
        "pages": counts["pages"],
        "retrieval": (
            "Hybrid (semantic + keyword) with reciprocal-rank fusion"
            if dense_enabled
            else "Keyword search (BM25)"
        ),
    }


@application.get("/api/documents")
async def list_documents(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    rag_store = get_store()
    await ensure_user_sample(rag_store, user["id"])
    documents = await run_in_threadpool(rag_store.list_documents, user["id"])
    return {
        "documents": documents,
        "total_chunks": sum(doc["chunks"] for doc in documents),
        "total_pages": sum(doc["pages"] for doc in documents),
    }


@application.post("/api/documents")
async def upload_documents(files: list[UploadFile] = File(...), user: dict[str, Any] = Depends(require_user)) -> JSONResponse:
    rag_store = get_store()
    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one PDF to upload.")
    if len(files) > settings.max_files:
        raise HTTPException(status_code=400, detail=f"Upload up to {settings.max_files} PDFs at a time.")

    documents: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for upload in files:
        name = Path(upload.filename or "Untitled.pdf").name[:180] or "Untitled.pdf"
        try:
            suffix = Path(name).suffix.lower()
            if suffix not in {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}:
                raise IngestError("Only PDF and image files are supported.")
            data = await upload.read(settings.max_file_bytes + 1)
            if not data:
                raise IngestError("This file is empty.")
            if len(data) > settings.max_file_bytes:
                raise IngestError(f"This file is larger than {settings.max_file_mb} MB.")
            if suffix == ".pdf":
                if b"%PDF" not in data[:1024]:
                    raise IngestError("This file is not a valid PDF.")
                result = await run_in_threadpool(rag_store.ingest_pdf, name, data, user_id=user["id"])
            else:
                rag_assistant = get_assistant()
                description = None
                if rag_assistant.configured and settings.llm_vision:
                    description = await rag_assistant.describe_image(data, name)
                result = await run_in_threadpool(rag_store.ingest_image, name, data, description, user_id=user["id"])
            documents.append(result)
        except IngestError as exc:
            errors.append({"filename": name, "error": str(exc)})
        except Exception:  # noqa: BLE001
            logger.exception("Unexpected upload error for %s", name)
            errors.append({"filename": name, "error": "Unexpected error while reading this PDF."})
        finally:
            await upload.close()

    payload = {"documents": documents, "errors": errors}
    return JSONResponse(payload, status_code=200 if documents else 422)


@application.post("/api/sample")
async def add_sample_document(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    """Add the bundled demo guide with one click from the empty desk."""
    rag_store = get_store()
    if not SAMPLE_PDF.is_file():
        raise HTTPException(status_code=404, detail="The sample PDF is not available in this copy of the project.")
    try:
        document = await run_in_threadpool(rag_store.ingest_pdf, SAMPLE_PDF.name, SAMPLE_PDF.read_bytes(), user_id=user["id"])
    except IngestError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"documents": [document], "errors": []}


@application.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str, user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    rag_store = get_store()
    deleted = await run_in_threadpool(rag_store.delete_document, doc_id, user_id=user["id"])
    if not deleted:
        raise HTTPException(status_code=404, detail="That document is not in the library.")
    return {"deleted": doc_id}


@application.get("/api/images/{doc_id}")
async def get_image(doc_id: str, user: dict[str, Any] = Depends(require_user)) -> Response:
    rag_store = get_store()
    data = await run_in_threadpool(rag_store.get_image_bytes, doc_id, user["id"])
    if not data:
        raise HTTPException(status_code=404, detail="That image is not available.")
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@application.get("/api/tts")
async def text_to_speech(text: str, user: dict[str, Any] = Depends(require_user)) -> Response:
    """Generate read-aloud audio with a female voice."""
    text = (text or "").strip()[:1000]
    if not text:
        raise HTTPException(status_code=400, detail="Text is required.")

    try:
        import edge_tts

        communicate = edge_tts.Communicate(
            text,
            "en-US-AriaNeural",
            rate="+10%",
            pitch="+5Hz",
        )
        audio = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                audio.extend(chunk["data"])
        audio = bytes(audio)
    except Exception:  # noqa: BLE001
        logger.warning("Text-to-speech failed")
        raise HTTPException(status_code=502, detail="Could not generate speech.")
    if not audio:
        raise HTTPException(status_code=502, detail="Could not generate speech.")
    return Response(content=audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@application.post("/api/transcribe")
async def transcribe_audio(file: UploadFile | None = File(None), user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    if file is None:
        raise HTTPException(status_code=422, detail="A file is required.")
    rag_assistant = get_assistant()
    if not settings.llm_transcribe_model or not settings.llm_api_key:
        raise HTTPException(status_code=501, detail="Voice transcription is not configured on this server.")
    data = await file.read(settings.max_file_bytes + 1)
    if not data:
        raise HTTPException(status_code=400, detail="This audio file is empty.")
    try:
        import httpx
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="httpx is not installed.") from exc
    base_url = settings.llm_base_url.rstrip("/")
    url = base_url + "/audio/transcriptions"
    filename = Path(file.filename or "audio.webm").name
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                data={"model": settings.llm_transcribe_model},
                files={"file": (filename, data, file.content_type or "audio/webm")},
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Transcription request failed: %s", exc)
        raise HTTPException(status_code=502, detail="The transcription service could not be reached.") from exc
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail="The transcription service rejected the audio.")
    try:
        payload = response.json()
    except Exception:  # noqa: BLE001
        payload = {"text": response.text}
    text = str(payload.get("text") or payload.get("transcript") or "").strip()
    if not text:
        raise HTTPException(status_code=502, detail="No speech was detected.")
    return {"text": text}


@application.get("/api/suggestions")
async def suggestions(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    rag_store = get_store()
    await ensure_user_sample(rag_store, user["id"])
    prompts = await run_in_threadpool(rag_store.suggestions, user["id"])
    return {"suggestions": prompts}


@application.post("/api/auth/signup")
async def signup(payload: AuthRequest, request: Request) -> dict[str, Any]:
    _require_secret()
    ip = client_ip(request)
    check_auth_rate_limit(f"signup:{ip}")
    check_auth_rate_limit(f"signup:{payload.username.strip().lower()}")
    user_id = create_user(payload.username.strip(), payload.password)
    return {"token": issue_token(payload.username.strip(), user_id), "username": payload.username.strip()}


@application.post("/api/auth/login")
async def login(payload: AuthRequest, request: Request) -> dict[str, Any]:
    _require_secret()
    ip = client_ip(request)
    check_auth_rate_limit(f"login:{ip}")
    check_auth_rate_limit(f"login:{payload.username.strip().lower()}")
    user_id = authenticate(payload.username.strip(), payload.password)
    return {"token": issue_token(payload.username.strip(), user_id), "username": payload.username.strip()}


@application.get("/api/auth/me")
async def me(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    return {"id": user["id"], "username": user["username"]}


@application.post("/api/chat")
async def chat(payload: ChatRequest, request: Request, user: dict[str, Any] = Depends(require_user)) -> StreamingResponse:
    check_rate_limit(user["id"])
    return StreamingResponse(
        stream_chat(payload, request, user["id"]),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def stream_chat(payload: ChatRequest, request: Request, user_id: str) -> AsyncIterator[str]:
    rag_store = get_store()
    rag_assistant = get_assistant()
    question = payload.question.strip()
    history = [{"role": turn.role, "content": turn.content} for turn in payload.history[-8:]]

    counts = await run_in_threadpool(rag_store.stats, user_id)
    if counts["documents"] == 0 and not rag_assistant.configured:
        yield sse(
            {
                "type": "meta",
                "sources": [],
                "confidence": rag_store._confidence([]),
                "stats": {"chunks_searched": 0, "docs_searched": 0, "passages_selected": 0, "documents": 0},
                "mode": "none",
            }
        )
        message = "Your library is empty. Add a PDF first, then ask me about it."
        async for piece in stream_words(message):
            yield sse({"type": "token", "text": piece})
        yield sse({"type": "done", "answer": message, "cited": [], "mode": "none"})
        return

    # Follow-up questions are rewritten into standalone queries before retrieval.
    # The free Pollinations endpoint is rate-limited, so skip the extra LLM call there.
    retrieval_query = question
    if rag_assistant.configured and history and "pollinations.ai" not in settings.llm_base_url:
        retrieval_query = await rag_assistant.condense_question(question, history)

    try:
        sources, confidence, stats = await run_in_threadpool(rag_store.search, retrieval_query, payload.doc_ids, user_id)
    except Exception:  # noqa: BLE001
        logger.exception("Retrieval failed")
        yield sse({"type": "error", "message": "Search failed while reading your library. Try again."})
        return

    mode = "llm" if rag_assistant.configured else "extractive"
    # Only treat retrieved passages as usable evidence when they actually match
    # the question. General questions (low/no grounding) are answered from the
    # model's own knowledge without citations.
    llm_sources = sources if confidence.get("level") in {"high", "medium"} else []
    yield sse(
        {
            "type": "meta",
            "sources": sources,
            "confidence": confidence,
            "stats": stats,
            "mode": mode,
            "retrieval_query": retrieval_query if retrieval_query != question else None,
        }
    )

    if not sources and not rag_assistant.configured:
        message = (
            "I couldn't find anything in your documents that relates to that question, "
            "and no answer model is connected. Add a PDF or configure an LLM."
        )
        async for piece in stream_words(message):
            yield sse({"type": "token", "text": piece})
        yield sse({"type": "done", "answer": message, "cited": [], "mode": mode})
        return

    if rag_assistant.configured:
        answer_parts: list[str] = []
        try:
            async for delta in rag_assistant.stream_answer(question, llm_sources, payload.mode, history):
                if await request.is_disconnected():
                    return
                if not delta:
                    continue
                answer_parts.append(delta)
                yield sse({"type": "token", "text": delta})
            answer = "".join(answer_parts).strip()
            if not answer:
                raise RuntimeError("The model returned an empty response.")
            yield sse(
                {
                    "type": "done",
                    "answer": answer,
                    "cited": cited_ids(answer, len(llm_sources)),
                    "mode": "llm",
                }
            )
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Answer model failed: %s", exc)
            if answer_parts:
                partial = "".join(answer_parts).strip()
                yield sse(
                    {
                        "type": "done",
                        "answer": partial,
                        "cited": cited_ids(partial, len(llm_sources)),
                        "mode": "llm",
                        "warning": "The answer stream stopped early. Check the model connection and try again.",
                    }
                )
                return
            yield sse({"type": "notice", "message": friendly_llm_error(exc)})

    fallback = rag_assistant.extractive_answer(question, llm_sources)
    async for piece in stream_words(fallback):
        if await request.is_disconnected():
            return
        yield sse({"type": "token", "text": piece})
    yield sse(
        {
            "type": "done",
            "answer": fallback,
            "cited": cited_ids(fallback, len(llm_sources)),
            "mode": "extractive" if not rag_assistant.configured else "extractive-fallback",
        }
    )


# ------------------------------------------------------------------- static app
@application.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@application.get("/login")
async def login_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "login.html")


application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
