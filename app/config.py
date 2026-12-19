from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

BYTEPLUS_BASE_URL = "https://ark.ap-southeast.bytepluses.com/api/v3"
BYTEPLUS_DEFAULT_MODEL = "seed-2-0-lite-260428"


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_vision: bool
    llm_transcribe_model: str
    llm_temperature: float
    top_k: int
    fetch_k: int
    chunk_size: int
    chunk_overlap: int
    max_file_mb: int
    max_files: int

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key and self.llm_model)

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024

    @property
    def vision_configured(self) -> bool:
        return bool(self.llm_configured and self.llm_vision)

    @property
    def provider(self) -> str:
        if not self.llm_configured:
            return "Offline extractive preview"
        if "bytepluses.com" in self.llm_base_url:
            return "BytePlus ModelArk"
        if "openrouter.ai" in self.llm_base_url:
            return "OpenRouter"
        if "generativelanguage.googleapis.com" in self.llm_base_url:
            return "Google AI Studio"
        if not self.llm_base_url:
            return "OpenAI"
        return urlparse(self.llm_base_url).netloc or "Custom endpoint"

    @property
    def display_model(self) -> str:
        return self.llm_model if self.llm_configured else "extractive preview"


def _load_settings() -> Settings:
    explicit_key = os.getenv("LLM_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    ark_key = os.getenv("ARK_API_KEY", "").strip()
    api_key = explicit_key or openai_key or ark_key

    base_url = os.getenv("LLM_BASE_URL", "").strip() or os.getenv("OPENAI_BASE_URL", "").strip()
    if not base_url and ark_key and not openai_key and not explicit_key:
        base_url = BYTEPLUS_BASE_URL

    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        model = BYTEPLUS_DEFAULT_MODEL if "bytepluses.com" in base_url else "gpt-4o-mini"

    vision_raw = os.getenv("LLM_VISION", "").strip().lower()
    vision = vision_raw in {"1", "true", "yes", "on"}

    return Settings(
        data_dir=Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data"))),
        llm_api_key=api_key,
        llm_base_url=base_url,
        llm_model=model,
        llm_vision=vision,
        llm_transcribe_model=os.getenv("LLM_TRANSCRIBE_MODEL", "").strip(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.15")),
        top_k=_env_int("RAG_TOP_K", 6),
        fetch_k=_env_int("RAG_FETCH_K", 24),
        chunk_size=_env_int("RAG_CHUNK_SIZE", 1100),
        chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 180),
        max_file_mb=_env_int("MAX_FILE_MB", 25),
        max_files=_env_int("MAX_FILES", 5),
    )


settings = _load_settings()
