"""FastAPI backend for the Interactive "RAG From Scratch" Teaching Lab.

Run with:
    python -m uvicorn web.server:app --reload
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag.chunker import chunk_document
from rag.cleaner import (
    SUPPORTED_EXTENSIONS,
    is_outdated_doc_enabled,
    list_library_files,
    load_document,
    set_outdated_doc_enabled,
)
from rag.config import (
    DOCS_DIR,
    RAGConfig,
    detect_available_providers,
    resolve_active_provider,
)
from rag.evaluator import run_evaluation
from rag.pipeline import answer_question, ingest_library
from rag.providers import embed_texts
from rag.similarity import cosine_similarity, dot_product, euclidean_distance
from rag.vector_store import VectorStore

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="RAG From Scratch — Glass-Box Teaching Lab", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

runtime_config = RAGConfig()


def _ensure_store_loaded() -> VectorStore:
    store = VectorStore()
    if not store.load():
        ingest_library(runtime_config, clean_enabled=True, strategy="paragraph", chunk_size=480, chunk_overlap=80)
        store.load()
    return store


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class ProviderUpdateRequest(BaseModel):
    provider: str = "auto"
    ollama_base_url: Optional[str] = None
    ollama_embed_model: Optional[str] = None
    ollama_chat_model: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_embed_model: Optional[str] = None
    gemini_chat_model: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_embed_model: Optional[str] = None
    openai_chat_model: Optional[str] = None


class IngestRequest(BaseModel):
    clean_enabled: bool = True
    strategy: str = "paragraph"
    chunk_size: int = Field(default=480, ge=80, le=1600)
    chunk_overlap: int = Field(default=80, ge=0, le=500)


class SimilarityDemoRequest(BaseModel):
    text_a: str
    text_b: str


class QueryRequest(BaseModel):
    question: str
    search_mode: str = "hybrid"
    top_k: int = Field(default=4, ge=1, le=15)
    use_reranker: bool = True
    reranker_type: str = "feature"
    threshold_enabled: bool = True
    threshold: float = Field(default=0.35, ge=0.0, le=0.95)
    prompt_mode: str = "strict"
    bury_in_middle: bool = False
    include_closed_book: bool = True


class EvaluateRequest(BaseModel):
    search_mode: str = "hybrid"
    top_k: int = Field(default=4, ge=1, le=15)
    use_reranker: bool = True
    threshold_enabled: bool = True
    threshold: float = Field(default=0.35, ge=0.0, le=0.95)
    prompt_mode: str = "strict"


class ToggleOutdatedRequest(BaseModel):
    enabled: bool


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
def get_status() -> dict:
    store = _ensure_store_loaded()
    staleness = store.check_staleness()
    return {
        "active_provider": resolve_active_provider(runtime_config),
        "available_providers": detect_available_providers(runtime_config),
        "config": runtime_config.to_public_dict(),
        "index_meta": store.meta,
        "staleness": staleness,
        "outdated_doc_enabled": is_outdated_doc_enabled(),
        "coords_2d": store.coords_2d,
    }


@app.post("/api/provider")
def update_provider(req: ProviderUpdateRequest) -> dict:
    if req.provider.lower() not in {"auto", "ollama", "gemini", "openai", "demo"}:
        raise HTTPException(status_code=400, detail="Unsupported provider.")
    runtime_config.provider = req.provider.lower()
    if req.ollama_base_url:
        runtime_config.ollama_base_url = req.ollama_base_url.rstrip("/")
    if req.ollama_embed_model:
        runtime_config.ollama_embed_model = req.ollama_embed_model.strip()
    if req.ollama_chat_model:
        runtime_config.ollama_chat_model = req.ollama_chat_model.strip()
    if req.gemini_api_key:
        runtime_config.gemini_api_key = req.gemini_api_key.strip()
    if req.gemini_embed_model:
        runtime_config.gemini_embed_model = req.gemini_embed_model.strip()
    if req.gemini_chat_model:
        runtime_config.gemini_chat_model = req.gemini_chat_model.strip()
    if req.openai_api_key:
        runtime_config.openai_api_key = req.openai_api_key.strip()
    if req.openai_embed_model:
        runtime_config.openai_embed_model = req.openai_embed_model.strip()
    if req.openai_chat_model:
        runtime_config.openai_chat_model = req.openai_chat_model.strip()

    return {
        "active_provider": resolve_active_provider(runtime_config),
        "available_providers": detect_available_providers(runtime_config),
        "config": runtime_config.to_public_dict(),
    }


@app.get("/api/documents")
def get_documents(
    clean_enabled: bool = Query(default=True),
    strategy: str = Query(default="paragraph"),
    chunk_size: int = Query(default=480, ge=80, le=1600),
    chunk_overlap: int = Query(default=80, ge=0, le=500),
) -> dict:
    files = list_library_files()
    docs_out = []
    total_chunks = 0
    for path in files:
        doc = load_document(path, clean_enabled=clean_enabled)
        chunks = chunk_document(doc, strategy=strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        total_chunks += len(chunks)
        docs_out.append(
            {
                "filename": doc["filename"],
                "metadata": doc["metadata"],
                "stats": doc["stats"],
                "raw_text": doc["raw_text"],
                "cleaned_text": doc["cleaned_text"],
                "active_text": doc["text"],
                "chunk_count": len(chunks),
                "cut_mid_word_count": sum(1 for c in chunks if c.get("cut_mid_word")),
                "cut_mid_sentence_count": sum(1 for c in chunks if c.get("cut_mid_sentence")),
                "chunks": [
                    {
                        "chunk_id": c["chunk_id"],
                        "start_char": c["start_char"],
                        "end_char": c["end_char"],
                        "overlap_from_prev_chars": c["overlap_from_prev_chars"],
                        "overlap_to_next_chars": c.get("overlap_to_next_chars", 0),
                        "cut_mid_word": c["cut_mid_word"],
                        "cut_mid_sentence": c.get("cut_mid_sentence", False),
                        "boundary_status": c.get("boundary_status", "sentence"),
                        "text": c["text"],
                        "char_count": c["metadata"]["char_count"],
                        "approx_tokens": c["metadata"]["approx_tokens"],
                    }
                    for c in chunks
                ],
            }
        )
    return {
        "outdated_doc_enabled": is_outdated_doc_enabled(),
        "total_documents": len(docs_out),
        "total_chunks": total_chunks,
        "documents": docs_out,
    }


@app.get("/api/catalog")
def get_catalog() -> dict:
    """Return human-readable preview of the plain-list vector catalog (Step 4)."""
    store = _ensure_store_loaded()
    return {
        "meta": store.meta,
        "staleness": store.check_staleness(),
        "coords_2d": store.coords_2d,
        "records": [
            {
                "chunk_id": r["chunk_id"],
                "source": r["source"],
                "effective_date": r["metadata"].get("effective_date", "unknown"),
                "is_outdated": bool(r["metadata"].get("is_outdated", False)),
                "char_count": r["metadata"].get("char_count", len(r["text"])),
                "strategy": r["metadata"].get("strategy", ""),
                "vector_dim": len(r["embedding"]),
                "vector_preview": [round(x, 4) for x in r["embedding"][:10]],
                "text": r["text"],
            }
            for r in store.records
        ],
    }


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )
    safe_name = Path(file.filename or "uploaded.txt").name
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    target = DOCS_DIR / safe_name
    content = await file.read()
    target.write_bytes(content)

    store = _ensure_store_loaded()
    return {"uploaded": safe_name, "bytes": len(content), "staleness": store.check_staleness()}


@app.post("/api/simulate-edit")
def simulate_file_edit() -> dict:
    """Append or strip a tiny trailing timestamp comment to demo stale-index detection."""
    target = DOCS_DIR / "04_robotics_lab_safety.txt"
    text = target.read_text(encoding="utf-8")
    marker = "\n\n[Updated safety note: check emergency eyewash monthly.]"
    if marker in text:
        updated = text.replace(marker, "")
        action = "reverted"
    else:
        updated = text + marker
        action = "edited"
    target.write_text(updated, encoding="utf-8")
    store = _ensure_store_loaded()
    return {"file": target.name, "action": action, "staleness": store.check_staleness()}


@app.post("/api/toggle-outdated")
def toggle_outdated(req: ToggleOutdatedRequest) -> dict:
    enabled = set_outdated_doc_enabled(req.enabled)
    store = _ensure_store_loaded()
    return {
        "outdated_doc_enabled": enabled,
        "staleness": store.check_staleness(),
    }


@app.post("/api/ingest")
def run_ingest(req: IngestRequest) -> dict:
    try:
        summary = ingest_library(
            runtime_config,
            clean_enabled=req.clean_enabled,
            strategy=req.strategy,
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
        )
        return summary
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/api/similarity-demo")
def similarity_demo(req: SimilarityDemoRequest) -> dict:
    if not req.text_a.strip() or not req.text_b.strip():
        raise HTTPException(status_code=400, detail="Enter both sentences to compare.")
    try:
        vecs, provider, model = embed_texts([req.text_a, req.text_b], runtime_config)
        va, vb = vecs[0], vecs[1]
        return {
            "provider": provider,
            "model": model,
            "dimensions": len(va),
            "cosine_similarity": round(cosine_similarity(va, vb), 4),
            "dot_product": round(dot_product(va, vb), 4),
            "euclidean_distance": round(euclidean_distance(va, vb), 4),
            "vec_a_preview": [round(x, 4) for x in va[:48]],
            "vec_b_preview": [round(x, 4) for x in vb[:48]],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}") from exc


@app.post("/api/query")
def query_rag(req: QueryRequest) -> dict:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Please enter a question.")
    try:
        store = _ensure_store_loaded()
        result = answer_question(
            req.question.strip(),
            runtime_config,
            store=store,
            search_mode=req.search_mode,
            top_k=req.top_k,
            use_reranker=req.use_reranker,
            reranker_type=req.reranker_type,
            threshold_enabled=req.threshold_enabled,
            threshold=req.threshold,
            prompt_mode=req.prompt_mode,
            bury_in_middle=req.bury_in_middle,
            include_closed_book=req.include_closed_book,
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc


@app.post("/api/evaluate")
def evaluate_rag(req: EvaluateRequest) -> dict:
    try:
        store = _ensure_store_loaded()
        report = run_evaluation(
            runtime_config,
            store=store,
            search_mode=req.search_mode,
            top_k=req.top_k,
            use_reranker=req.use_reranker,
            threshold_enabled=req.threshold_enabled,
            threshold=req.threshold,
            prompt_mode=req.prompt_mode,
        )
        return report
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc
