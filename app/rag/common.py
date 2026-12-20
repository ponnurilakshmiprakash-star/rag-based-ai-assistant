from __future__ import annotations

import hashlib
import io
import math
import re
from collections import Counter
from typing import Any

from pypdf import PdfReader

PAGE_NUMBER_RE = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$", re.IGNORECASE)
HEADER_NUMBER_RE = re.compile(r"\s+\d{1,4}$")
MAX_PDF_IMAGES = 24
MIN_IMAGE_SIDE = 64


class IngestError(ValueError):
    """A PDF could not be ingested. The message is safe to show to the user."""


def image_id_from_url(url: str) -> str:
    return str(url or "").rstrip("/").rsplit("/", 1)[-1]


def _normalize_pdf_image(raw: bytes) -> bytes | None:
    try:
        from PIL import Image

        image = Image.open(io.BytesIO(raw))
        image.load()
        if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            image = background
        else:
            image = image.convert("RGB")
        width, height = image.size
        if width < MIN_IMAGE_SIDE or height < MIN_IMAGE_SIDE:
            return None
        image.thumbnail((1600, 1600))
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=85, optimize=True)
        return out.getvalue()
    except Exception:  # noqa: BLE001
        return None


def extract_page_images(data: bytes, max_images: int = MAX_PDF_IMAGES) -> dict[int, list[bytes]]:
    """Return normalized JPEG bytes for each PDF page that has embedded images."""
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception:  # noqa: BLE001
        return {}
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception:  # noqa: BLE001
            unlocked = 0
        if not unlocked:
            return {}
    images_by_page: dict[int, list[bytes]] = {}
    seen: set[str] = set()
    total = 0
    for page_number, page in enumerate(reader.pages, start=1):
        if total >= max_images:
            break
        try:
            page_images = list(page.images)
        except Exception:  # noqa: BLE001
            continue
        normalized_page: list[bytes] = []
        for image_file in page_images:
            if total >= max_images:
                break
            try:
                raw = image_file.data
            except Exception:  # noqa: BLE001
                continue
            if not raw:
                continue
            normalized = _normalize_pdf_image(raw)
            if not normalized:
                continue
            digest = hashlib.sha1(normalized).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            normalized_page.append(normalized)
            total += 1
        if normalized_page:
            images_by_page[page_number] = normalized_page
    return images_by_page


def clean_pages(raw_pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    page_count = len(raw_pages)
    line_counts: Counter[tuple[str, bool]] = Counter()
    for _, text in raw_pages:
        seen: set[tuple[str, bool]] = set()
        for line in text.splitlines():
            cleaned = " ".join(line.split())
            if not (0 < len(cleaned) <= 90):
                continue
            seen.add((cleaned, False))
            without_number = HEADER_NUMBER_RE.sub("", cleaned).strip()
            if without_number:
                seen.add((without_number, True))
        line_counts.update(seen)

    repeated: set[str] = set()
    if page_count >= 3:
        threshold = max(3, math.ceil(page_count * 0.5))
        for (line, _), count in line_counts.items():
            if count >= threshold and len(line.split()) <= 8:
                repeated.add(line)

    cleaned_pages: list[tuple[int, str]] = []
    for page_number, text in raw_pages:
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
        text = re.sub(r"-\n(?=[a-z])", "", text)
        lines: list[str] = []
        for raw_line in text.split("\n"):
            line = " ".join(raw_line.split())
            if not line:
                lines.append("")
                continue
            header_key = HEADER_NUMBER_RE.sub("", line).strip()
            if PAGE_NUMBER_RE.match(line) or line in repeated or (header_key and header_key in repeated):
                continue
            lines.append(line)

        merged = ""
        for line in lines:
            if not line:
                merged = merged.rstrip() + "\n\n"
            else:
                if merged and not merged.endswith("\n"):
                    merged += " "
                merged += line
        merged = re.sub(r"\n{3,}", "\n\n", merged).strip()
        if merged:
            cleaned_pages.append((page_number, merged))
    return cleaned_pages


def extract_pages(data: bytes) -> tuple[list[tuple[int, str]], int]:
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise IngestError("This file could not be read as a PDF.") from exc

    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception:  # noqa: BLE001
            unlocked = 0
        if not unlocked:
            raise IngestError("This PDF is password-protected. Remove the password and try again.")

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise IngestError("This PDF has no pages.")

    raw_pages: list[tuple[int, str]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            text = ""
        raw_pages.append((page_number, text))

    cleaned = clean_pages(raw_pages)
    if sum(len(text) for _, text in cleaned) < 40:
        raise IngestError("No selectable text found. This looks like a scanned PDF; run OCR on it first.")
    return cleaned, total_pages
