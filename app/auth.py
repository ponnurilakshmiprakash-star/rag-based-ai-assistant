from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt

import bcrypt
import httpx
from fastapi import HTTPException, Request

AUTH_SECRET = os.getenv("AUTH_SECRET", "").strip()


def is_production() -> bool:
    env = (os.getenv("ENV") or os.getenv("ENVIRONMENT") or os.getenv("APP_ENV") or "").strip().lower()
    if env in {"production", "prod"}:
        return True
    if os.getenv("VERCEL", "").strip() == "1":
        return True
    if os.getenv("VERCEL_ENV", "").strip().lower() in {"production", "preview"}:
        return True
    return False


UPSTASH_URL = os.getenv("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
UPSTASH_TOKEN = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
DAILY_LIMIT = int(os.getenv("DAILY_MESSAGE_LIMIT", "20") or "20")

JWT_ALG = "HS256"


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("ascii"))
    except Exception:  # noqa: BLE001
        return False


def issue_token(username: str, user_id: str) -> str:
    _require_secret()
    payload = {
        "sub": user_id,
        "username": username,
        "iat": int(time.time()),
        "exp": int(time.time()) + 60 * 60 * 24 * 7,  # 7 days
    }
    return jwt.encode(payload, AUTH_SECRET, algorithm=JWT_ALG)


def verify_token(token: str) -> dict[str, Any]:
    _require_secret()
    try:
        return jwt.decode(token, AUTH_SECRET, algorithms=[JWT_ALG])
    except jwt.PyJWTError:  # noqa: BLE001
        raise HTTPException(status_code=401, detail="Invalid or expired token.")


class UpstashUnavailable(Exception):
    """Raised when Upstash is configured but the request fails."""


def upstash_configured() -> bool:
    return bool(UPSTASH_URL and UPSTASH_TOKEN)


def _redis_command(*args: str) -> Any:
    if not upstash_configured():
        return None
    try:
        with httpx.Client(timeout=10) as client:
            resp = client.post(
                UPSTASH_URL,
                headers={"Authorization": f"Bearer {UPSTASH_TOKEN}", "Content-Type": "application/json"},
                json=[list(args)],
            )
        if resp.status_code >= 400:
            raise UpstashUnavailable(f"Upstash returned HTTP {resp.status_code}")
        data = resp.json()
        if isinstance(data, dict):
            return data.get("result")
        if isinstance(data, list) and data:
            return data[0].get("result") if isinstance(data[0], dict) else data[0]
        return None
    except UpstashUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001
        raise UpstashUnavailable(str(exc)) from exc


def redis_get(key: str) -> str | None:
    res = _redis_command("GET", key)
    return None if res is None else str(res)


def redis_set(key: str, value: str, ex: int | None = None) -> None:
    args = ["SET", key, value]
    if ex:
        args += ["EX", str(ex)]
    _redis_command(*args)


def redis_incr(key: str) -> int:
    res = _redis_command("INCR", key)
    try:
        return int(res)
    except (TypeError, ValueError):
        return 0


def redis_expire(key: str, seconds: int) -> None:
    _redis_command("EXPIRE", key, str(seconds))


def seconds_until_midnight_utc() -> int:
    now = datetime.now(timezone.utc)
    midnight = datetime(now.year, now.month, now.day, tzinfo=timezone.utc)
    next_mid = midnight + timedelta(days=1)
    return max(60, int((next_mid - now).total_seconds()))


# ---------- user storage ----------

_mem_users: dict[str, dict[str, str]] = {}


def _require_secret() -> None:
    if not AUTH_SECRET:
        raise HTTPException(status_code=401, detail="Authentication is required.")


def _user_key(username: str) -> str:
    return f"asuna:user:{username.lower()}"


def _load_user(username: str) -> dict[str, Any] | None:
    """Return the stored user dict, or None if not found. Raises 503 if the store is unavailable."""
    if not upstash_configured():
        return _mem_users.get(username.lower())
    key = _user_key(username)
    try:
        raw = redis_get(key)
    except UpstashUnavailable as exc:
        raise HTTPException(status_code=503, detail="User store unavailable. Try again later.") from exc
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:  # noqa: BLE001
        return None


def create_user(username: str, password: str) -> str:
    existing = _load_user(username)
    if existing is not None:
        raise HTTPException(status_code=409, detail="Username already taken.")
    user_id = uuid.uuid4().hex[:12]
    record = {"id": user_id, "username": username, "password_hash": hash_password(password)}
    if not upstash_configured():
        _mem_users[username.lower()] = record
        return user_id
    try:
        redis_set(_user_key(username), json.dumps(record))
    except UpstashUnavailable as exc:
        raise HTTPException(status_code=503, detail="User store unavailable. Try again later.") from exc
    return user_id


def authenticate(username: str, password: str) -> str:
    data = _load_user(username)
    if not data or not verify_password(password, data.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return str(data.get("id") or username.lower())


def require_user(request: Request) -> dict[str, Any]:
    _require_secret()
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Login required.")
    token = auth[7:].strip()
    payload = verify_token(token)
    return {"id": str(payload.get("sub")), "username": str(payload.get("username"))}


# In-memory per-process rate limiter (fallback when Upstash is not configured).
_mem_rate_limits: dict[tuple[str, str], int] = {}

# In-memory per-process auth rate limiter (signup/login brute-force guard).
_mem_auth_limits: dict[str, list[float]] = {}
AUTH_RATE_LIMIT = 10  # attempts per window
AUTH_RATE_WINDOW = 900  # 15 minutes


def check_rate_limit(user_id: str) -> None:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if upstash_configured():
        key = f"asuna:rl:{user_id}:{today}"
        try:
            count = redis_incr(key)
            if count == 1:
                redis_expire(key, seconds_until_midnight_utc())
        except UpstashUnavailable as exc:
            raise HTTPException(status_code=503, detail="Rate limit service unavailable. Try again later.") from exc
        if count > DAILY_LIMIT:
            raise HTTPException(
                status_code=429,
                detail=f"Daily limit of {DAILY_LIMIT} messages reached. Try again tomorrow.",
            )
        return
    # Fallback: per-process in-memory counter (single instance / local dev).
    for key in list(_mem_rate_limits):
        if key[1] != today:
            del _mem_rate_limits[key]
    key = (user_id, today)
    count = _mem_rate_limits.get(key, 0) + 1
    _mem_rate_limits[key] = count
    if count > DAILY_LIMIT:
        raise HTTPException(
            status_code=429,
            detail=f"Daily limit of {DAILY_LIMIT} messages reached. Try again tomorrow.",
        )


def check_auth_rate_limit(identifier: str) -> None:
    """Limit signup/login attempts per IP/username to prevent brute force."""
    now = time.time()
    if upstash_configured():
        key = f"asuna:auth:{identifier}"
        try:
            count = redis_incr(key)
            if count == 1:
                redis_expire(key, AUTH_RATE_WINDOW)
        except UpstashUnavailable as exc:
            raise HTTPException(status_code=503, detail="Rate limit service unavailable. Try again later.") from exc
        if count > AUTH_RATE_LIMIT:
            raise HTTPException(status_code=429, detail="Too many attempts. Try again later.")
        return
    # in-memory fallback
    window_start = now - AUTH_RATE_WINDOW
    for key in list(_mem_auth_limits):
        filtered = [t for t in _mem_auth_limits[key] if t > window_start]
        if filtered:
            _mem_auth_limits[key] = filtered
        else:
            del _mem_auth_limits[key]
    attempts = _mem_auth_limits.get(identifier, [])
    if len(attempts) >= AUTH_RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Too many attempts. Try again later.")
    _mem_auth_limits[identifier] = attempts + [now]