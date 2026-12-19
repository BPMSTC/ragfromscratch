"""Step 1: Load and Clean Documents (Garbage In, Garbage Out).

Pulls raw text out of .html, .md, .txt, and .pdf files and explicitly strips:
  - HTML <script>, <style>, <nav>, <footer>, <aside>, and cookie banners
  - Repeating print headers/footers ("Page X of Y | CONFIDENTIAL...")
  - Broken line-wrap hyphenations ("au-\\nthentication" -> "authentication")
  - Messy ASCII table border lines and redundant whitespace

Keeps the raw extracted text alongside the cleaned text so students can compare
them side-by-side and see what happens when cleaning is turned OFF.
"""

from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

from rag.config import DOCS_DIR, DOCS_OPTIONAL_DIR, OUTDATED_FLAG_PATH, OUTDATED_FILENAME

SUPPORTED_EXTENSIONS = {".txt", ".md", ".html", ".htm", ".pdf"}

NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*Page\s+\d+\s+of\s+\d+.*$", re.IGNORECASE),
    re.compile(r".*CONFIDENTIAL\s*-\s*INTERNAL\s+PORTAL.*", re.IGNORECASE),
    re.compile(r"^\s*Last\s+printed\s+\d{2}/\d{2}/\d{4}.*$", re.IGNORECASE),
    re.compile(r"^\s*Copyright\s+\d{4}.*All\s+rights\s+reserved.*$", re.IGNORECASE),
]

ASCII_BORDER_PATTERN = re.compile(r"^\s*\+[-+=]+\+\s*$")
MD_SEPARATOR_PATTERN = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")


def is_outdated_doc_enabled() -> bool:
    """Return True if the optional Fall 2025 outdated policy trap is active."""
    return OUTDATED_FLAG_PATH.exists()


def set_outdated_doc_enabled(enabled: bool) -> bool:
    """Enable or disable inclusion of the outdated Fall 2025 policy document."""
    OUTDATED_FLAG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if enabled:
        OUTDATED_FLAG_PATH.write_text("enabled\n", encoding="utf-8")
    elif OUTDATED_FLAG_PATH.exists():
        OUTDATED_FLAG_PATH.unlink()
    return is_outdated_doc_enabled()


def list_library_files(include_optional_outdated: Optional[bool] = None) -> List[Path]:
    """Return sorted list of active documents in the library."""
    files: List[Path] = []
    if DOCS_DIR.exists():
        for p in sorted(DOCS_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(p)

    use_outdated = is_outdated_doc_enabled() if include_optional_outdated is None else include_optional_outdated
    if use_outdated:
        outdated_path = DOCS_OPTIONAL_DIR / OUTDATED_FILENAME
        if outdated_path.exists():
            files.append(outdated_path)

    return files


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file for stale-index detection."""
    hasher = hashlib.sha256()
    hasher.update(path.read_bytes())
    return hasher.hexdigest()


def extract_metadata_from_text(path: Path, text: str) -> Dict[str, Any]:
    """Extract lightweight document metadata (title, effective date, outdated flag)."""
    stem = path.stem
    title = stem.replace("_", " ").title()
    doc_id = stem
    effective_date = "unknown"
    is_outdated = "outdated" in path.name.lower() or "superseded" in text[:400].lower()

    # Check common header lines in sample documents
    for line in text.splitlines()[:15]:
        s = line.strip()
        if s.startswith("# "):
            title = s[2:].strip()
        elif s.lower().startswith("title:"):
            title = s.split(":", 1)[1].strip()
        elif s.lower().startswith("document id:"):
            doc_id = s.split(":", 1)[1].split("|")[0].strip()

        date_match = re.search(r"Effective\s+Date:\s*(\d{4}-\d{2}-\d{2})", s, re.IGNORECASE)
        if date_match:
            effective_date = date_match.group(1)

    return {
        "source": path.name,
        "doc_id": doc_id,
        "title": title,
        "effective_date": effective_date,
        "is_outdated": is_outdated,
        "file_type": path.suffix.lower().lstrip("."),
    }


def load_raw_document(path: Path) -> str:
    """Load raw text straight from disk (no cleaning applied yet)."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            pages.append(f"Page {idx} of {len(reader.pages)}\n{page_text}")
        return "\n\n".join(pages)
    return path.read_text(encoding="utf-8", errors="replace")


def _strip_html_blocks(raw_html: str) -> tuple[str, int, int]:
    """Remove HTML noise sections (<script>, <style>, <nav>, <footer>, <aside>, cookies) and tags."""
    boilerplate_removed = 0
    block_patterns = [
        re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL),
        re.compile(r"<style\b[^>]*>.*?</style>", re.IGNORECASE | re.DOTALL),
        re.compile(r"<nav\b[^>]*>.*?</nav>", re.IGNORECASE | re.DOTALL),
        re.compile(r"<footer\b[^>]*>.*?</footer>", re.IGNORECASE | re.DOTALL),
        re.compile(r"<aside\b[^>]*>.*?</aside>", re.IGNORECASE | re.DOTALL),
        re.compile(
            r'<div\b[^>]*class="[^"]*cookie[^"]*"[^>]*>.*?</div>',
            re.IGNORECASE | re.DOTALL,
        ),
        re.compile(r"<!--.*?-->", re.DOTALL),
    ]
    text = raw_html
    for pat in block_patterns:
        text, count = pat.subn("\n", text)
        boilerplate_removed += count

    # Preserve readable paragraph boundaries before stripping remaining tags
    text = re.sub(r"</?(p|div|h[1-6]|li|tr|br|section|article|main|head|body|title)[^>]*>", "\n\n", text, flags=re.IGNORECASE)
    tags_found = re.findall(r"<[^>]+>", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return text, boilerplate_removed, len(tags_found)


def _normalize_table_rows(lines: List[str]) -> tuple[List[str], int]:
    """Convert ASCII/Markdown table rows into readable labeled text and drop border lines."""
    cleaned: List[str] = []
    tables_normalized = 0
    current_headers: Optional[List[str]] = None

    for line in lines:
        if ASCII_BORDER_PATTERN.match(line) or MD_SEPARATOR_PATTERN.match(line):
            tables_normalized += 1
            continue

        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 3:
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            tables_normalized += 1
            if current_headers is None:
                current_headers = cells
                cleaned.append("Table Columns: " + ", ".join(cells))
            elif len(cells) == len(current_headers):
                pairs = [f"{h}: {v}" for h, v in zip(current_headers, cells) if v]
                cleaned.append(" | ".join(pairs))
            else:
                cleaned.append(" | ".join(cells))
            continue

        current_headers = None
        cleaned.append(line)

    return cleaned, tables_normalized


def clean_text(raw_text: str, file_type: str) -> Dict[str, Any]:
    """Clean extracted text and return both the result and transparent stats."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_len = len(text)

    html_blocks_removed = 0
    html_tags_removed = 0
    if file_type in {"html", "htm"}:
        text, html_blocks_removed, html_tags_removed = _strip_html_blocks(text)

    # Repair hyphenated words broken across line wraps (e.g., "au-\n  thentication" -> "authentication")
    hyphen_pattern = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
    text, hyphenations_repaired = hyphen_pattern.subn(r"\1\2", text)

    # Split into lines and strip repeating headers, footers, and ASCII table noise
    raw_lines = text.split("\n")
    kept_lines: List[str] = []
    noise_lines_removed = 0
    for line in raw_lines:
        if any(pat.match(line) for pat in NOISE_LINE_PATTERNS):
            noise_lines_removed += 1
            continue
        kept_lines.append(line)

    kept_lines, table_lines_normalized = _normalize_table_rows(kept_lines)

    # Join wrapped lines inside paragraphs while keeping blank-line paragraph breaks
    paragraphs: List[str] = []
    buffer: List[str] = []
    for line in kept_lines:
        stripped = re.sub(r"[ \t]+", " ", line).strip()
        if not stripped:
            if buffer:
                # Keep table rows or metadata header lines on separate lines
                if any(":" in b and ("|" in b or b.lower().startswith(("title:", "document id:", "effective date:", "version:", "location:"))) for b in buffer):
                    paragraphs.append("\n".join(buffer))
                else:
                    paragraphs.append(" ".join(buffer))
                buffer = []
            continue
        if stripped.startswith("#"):
            if buffer:
                paragraphs.append(" ".join(buffer))
                buffer = []
            paragraphs.append(re.sub(r"^#+\s*", "", stripped))
            continue
        # Keep individual normalized table rows readable
        if stripped.startswith("Table Columns:") or ("|" in stripped and ":" in stripped):
            if buffer:
                paragraphs.append(" ".join(buffer))
                buffer = []
            paragraphs.append(stripped)
            continue
        buffer.append(stripped)
    if buffer:
        paragraphs.append(" ".join(buffer))

    cleaned = "\n\n".join(paragraphs).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return {
        "cleaned_text": cleaned,
        "stats": {
            "raw_chars": raw_len,
            "cleaned_chars": len(cleaned),
            "chars_removed": max(0, raw_len - len(cleaned)),
            "reduction_pct": round((1 - (len(cleaned) / raw_len)) * 100, 1) if raw_len else 0.0,
            "html_blocks_removed": html_blocks_removed,
            "html_tags_removed": html_tags_removed,
            "noise_lines_removed": noise_lines_removed,
            "hyphenations_repaired": hyphenations_repaired,
            "table_lines_normalized": table_lines_normalized,
        },
    }


def load_document(path: Path, clean_enabled: bool = True) -> Dict[str, Any]:
    """Load a document and return raw text, cleaned text, active text, metadata, and stats."""
    raw_text = load_raw_document(path)
    file_type = path.suffix.lower().lstrip(".")
    clean_result = clean_text(raw_text, file_type)
    active_text = clean_result["cleaned_text"] if clean_enabled else raw_text
    metadata = extract_metadata_from_text(path, clean_result["cleaned_text"])
    metadata["clean_enabled"] = clean_enabled
    metadata["file_hash"] = file_sha256(path)
    metadata["mtime"] = path.stat().st_mtime

    return {
        "path": str(path),
        "filename": path.name,
        "raw_text": raw_text,
        "cleaned_text": clean_result["cleaned_text"],
        "text": active_text,
        "stats": clean_result["stats"],
        "metadata": metadata,
    }
