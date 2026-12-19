"""Configuration & live provider detection (zero framework magic).

Supports:
  - ollama : Local models over HTTP (http://localhost:11434)
  - gemini : Google Gemini REST API
  - openai : OpenAI REST API
  - demo   : Deterministic offline concept-vector simulator (zero setup)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any, Tuple

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
DOCS_OPTIONAL_DIR = BASE_DIR / "docs_optional"
DATA_DIR = BASE_DIR / "data"
EVAL_DIR = BASE_DIR / "eval"
VECTOR_STORE_PATH = DATA_DIR / "vector_store.json"
OUTDATED_FLAG_PATH = DATA_DIR / "active_outdated.flag"
OUTDATED_FILENAME = "05_academic_policies_fall_2025_OUTDATED.txt"

load_dotenv(BASE_DIR / ".env")


@dataclass
class RAGConfig:
    """Mutable runtime settings shared across the CLI and Web UI."""

    provider: str = field(default_factory=lambda: os.getenv("RAG_PROVIDER", "auto").strip().lower())
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    )
    ollama_embed_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip()
    )
    ollama_chat_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_CHAT_MODEL", "llama3.2").strip()
    )
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_embed_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
    )
    gemini_chat_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash").strip()
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_embed_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small").strip()
    )
    openai_chat_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip()
    )

    def to_public_dict(self) -> Dict[str, Any]:
        """Serialize config without leaking raw API keys."""
        data = asdict(self)
        data["has_gemini_key"] = bool(self.gemini_api_key)
        data["has_openai_key"] = bool(self.openai_api_key)
        data["gemini_api_key"] = "***configured***" if self.gemini_api_key else ""
        data["openai_api_key"] = "***configured***" if self.openai_api_key else ""
        return data


_OLLAMA_PROBE_CACHE: Dict[str, Tuple[float, bool]] = {}


def is_ollama_running(base_url: str, timeout: float = 0.6, cache_ttl: float = 15.0) -> bool:
    """Quick cached probe to see if a local Ollama server is reachable."""
    key = base_url.rstrip("/")
    now = time.monotonic()
    cached = _OLLAMA_PROBE_CACHE.get(key)
    if cached and (now - cached[0]) < cache_ttl:
        return cached[1]
    try:
        resp = httpx.get(f"{key}/api/tags", timeout=timeout)
        ok = resp.status_code == 200
    except Exception:
        ok = False
    _OLLAMA_PROBE_CACHE[key] = (now, ok)
    return ok


def detect_available_providers(config: RAGConfig) -> Dict[str, bool]:
    """Return which model providers are ready to use right now."""
    return {
        "demo": True,
        "ollama": is_ollama_running(config.ollama_base_url),
        "gemini": bool(config.gemini_api_key),
        "openai": bool(config.openai_api_key),
    }


def resolve_active_provider(config: RAGConfig) -> str:
    """Resolve `auto` to the best currently available provider."""
    requested = (config.provider or "auto").lower()
    if requested in {"ollama", "gemini", "openai", "demo"}:
        return requested

    # Auto priority: Gemini key -> OpenAI key -> local Ollama -> Demo fallback
    if config.gemini_api_key:
        return "gemini"
    if config.openai_api_key:
        return "openai"
    if is_ollama_running(config.ollama_base_url):
        return "ollama"
    return "demo"
