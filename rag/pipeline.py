"""End-to-End Two-Phase RAG Orchestrator (Steps 1 through 10).

Phase 1 (`ingest_library`):
  Load & clean documents -> Chunk -> Embed -> Save plain-list vector catalog + file hashes

Phase 2 (`answer_question`):
  Embed question -> Vector search + BM25 search -> Hybrid merge (RRF) -> Rerank ->
  "I Don't Know" threshold exit -> Assemble exact prompt -> Generate answer with citations
"""

from __future__ import annotations

import re
import time
from typing import Dict, Any, List, Optional

from rag.bm25 import BM25Index
from rag.chunker import chunk_document
from rag.cleaner import load_document, list_library_files
from rag.config import RAGConfig, VECTOR_STORE_PATH
from rag.hybrid import reciprocal_rank_fusion
from rag.prompt_builder import build_prompt
from rag.providers import embed_texts, generate_text
from rag.reranker import rerank_candidates
from rag.vector_store import VectorStore


def ingest_library(
    config: RAGConfig,
    *,
    clean_enabled: bool = True,
    strategy: str = "paragraph",
    chunk_size: int = 480,
    chunk_overlap: int = 80,
    include_optional_outdated: Optional[bool] = None,
    store_path=VECTOR_STORE_PATH,
) -> Dict[str, Any]:
    """Run Phase 1: prepare the library catalog ahead of query time."""
    t0 = time.perf_counter()
    files = list_library_files(include_optional_outdated=include_optional_outdated)

    loaded_docs = []
    all_chunks: List[Dict[str, Any]] = []
    file_snapshot: Dict[str, Dict[str, Any]] = {}

    for path in files:
        doc = load_document(path, clean_enabled=clean_enabled)
        loaded_docs.append(doc)
        file_snapshot[path.name] = {
            "file_hash": doc["metadata"]["file_hash"],
            "mtime": doc["metadata"]["mtime"],
            "title": doc["metadata"]["title"],
            "effective_date": doc["metadata"]["effective_date"],
            "is_outdated": doc["metadata"]["is_outdated"],
            "raw_chars": doc["stats"]["raw_chars"],
            "cleaned_chars": doc["stats"]["cleaned_chars"],
        }
        chunks = chunk_document(
            doc,
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(chunks)

    texts = [c["text"] for c in all_chunks]
    embeddings, provider_used, embed_model = embed_texts(texts, config) if texts else ([], "demo", "none")

    store = VectorStore(store_path)
    store.build(
        all_chunks,
        embeddings,
        provider=provider_used,
        embed_model=embed_model,
        file_snapshot=file_snapshot,
        settings={
            "clean_enabled": clean_enabled,
            "strategy": strategy,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
    )
    store.save()

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    cut_mid_word_count = sum(1 for c in all_chunks if c.get("cut_mid_word"))

    return {
        "meta": store.meta,
        "elapsed_ms": elapsed_ms,
        "documents_processed": len(loaded_docs),
        "chunks_created": len(all_chunks),
        "cut_mid_word_count": cut_mid_word_count,
        "coords_2d": store.coords_2d,
    }


def _extract_citations(answer: str, ordered_passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Parse [S1], [S2], ... citation tags out of the model's answer."""
    tags = sorted(set(int(m) for m in re.findall(r"\[S(\d+)\]", answer)))
    citations: List[Dict[str, Any]] = []
    for tag_num in tags:
        if 1 <= tag_num <= len(ordered_passages):
            p = ordered_passages[tag_num - 1]
            citations.append(
                {
                    "tag": f"S{tag_num}",
                    "chunk_id": p["chunk_id"],
                    "source": p["source"],
                    "effective_date": p.get("metadata", {}).get("effective_date", "unknown"),
                    "is_outdated": bool(p.get("metadata", {}).get("is_outdated", False)),
                    "preview": p["text"][:160].replace("\n", " "),
                }
            )
    return citations


def _detect_failure_warnings(
    *,
    question: str,
    selected: List[Dict[str, Any]],
    all_hybrid: List[Dict[str, Any]],
    top_k: int,
    threshold_check: Dict[str, Any],
    bury_in_middle: bool,
    buried_position: Optional[int],
    store_settings: Dict[str, Any],
    staleness: Dict[str, Any],
    prompt_mode: str,
    search_mode: str,
) -> List[Dict[str, str]]:
    """Surface transparent pedagogical warnings when students trigger known RAG traps."""
    warnings: List[Dict[str, str]] = []
    q_lower = question.lower()

    if staleness.get("is_stale"):
        warnings.append(
            {
                "type": "stale_index",
                "title": "Stale Index Detected",
                "detail": f"Library changed since last ingestion ({staleness['reason']}). Re-run Phase 1!",
            }
        )

    if any(p.get("metadata", {}).get("is_outdated") for p in selected):
        warnings.append(
            {
                "type": "near_miss_outdated",
                "title": "Outdated Lookalike Retrieved",
                "detail": "The superseded Fall 2025 policy entered your context alongside or instead of Fall 2026!",
            }
        )

    if not store_settings.get("clean_enabled", True):
        warnings.append(
            {
                "type": "dirty_data",
                "title": "Cleaning Is OFF (Garbage In, Garbage Out)",
                "detail": "Raw HTML tags, nav menus, and print headers are polluting your chunks and similarity scores.",
            }
        )

    if store_settings.get("strategy") == "fixed_chars" and store_settings.get("chunk_overlap", 0) == 0:
        warnings.append(
            {
                "type": "chunk_slicing",
                "title": "Fixed-Char Chunking With 0 Overlap",
                "detail": "Key sentences can be sliced in half across chunk boundaries, causing retrieval misses.",
            }
        )

    has_code = bool(re.search(r"\b[a-z]{2,}-\d+|\d{2}-\d{3}-\d{3}\b", q_lower))
    if has_code and search_mode == "vector":
        warnings.append(
            {
                "type": "exact_code_risk",
                "title": "Vector-Only Search on Exact Code",
                "detail": "Meaning embeddings blur similar part/course codes (like ZX-4821 vs ZX-4812). Try Hybrid Search!",
            }
        )

    if bury_in_middle and buried_position is not None:
        warnings.append(
            {
                "type": "lost_in_middle",
                "title": f"Lost in the Middle (Best Chunk Placed #{buried_position} of {len(selected)})",
                "detail": "LLMs pay most attention to the start and end of long prompts and often overlook the middle.",
            }
        )

    if top_k >= 10:
        warnings.append(
            {
                "type": "too_much_context",
                "title": f"Large Context Window (Top-K = {top_k})",
                "detail": "Stuffing extra chunks raises latency/cost and adds noise that can drown out the best answer.",
            }
        )

    if len(all_hybrid) > top_k:
        cutoff_neighbor = all_hybrid[top_k]
        if cutoff_neighbor.get("bm25_score", 0) > 2.0 or cutoff_neighbor.get("vector_score", 0) > 0.45:
            warnings.append(
                {
                    "type": "below_cutoff",
                    "title": f"Near-Miss Just Below Top-{top_k} Cutoff",
                    "detail": f"Chunk {cutoff_neighbor['chunk_id']} ranked #{top_k + 1} and was excluded from the prompt.",
                }
            )

    if any(kw in q_lower for kw in ("all documents", "entire institute", "how many total", "count every", "every safety rule")):
        warnings.append(
            {
                "type": "big_picture",
                "title": "Big-Picture / Aggregation Question",
                "detail": "Standard RAG only retrieves top-k chunks and cannot reliably count or summarize every document.",
            }
        )

    if prompt_mode == "loose":
        warnings.append(
            {
                "type": "hallucination_risk",
                "title": "Loose Grounding Prompt",
                "detail": "Without strict 'answer ONLY from passages' rules, the model may blend outside training memory.",
            }
        )

    if not threshold_check["passed"] and not threshold_check["enabled"]:
        warnings.append(
            {
                "type": "threshold_bypassed",
                "title": "Low Confidence — 'I Don't Know' Exit Is OFF",
                "detail": (
                    f"Best vector match ({threshold_check['best_vector_score']:.2f}) is below "
                    f"the recommended cutoff ({threshold_check['threshold']:.2f}), yet the system still forced a guess!"
                ),
            }
        )

    return warnings


def retrieve_only(
    question: str,
    store: VectorStore,
    config: RAGConfig,
    *,
    search_mode: str = "hybrid",
    top_k: int = 4,
    use_reranker: bool = True,
    reranker_type: str = "feature",
    candidate_pool: int = 18,
) -> Dict[str, Any]:
    """Run Steps 5, 6, and 7 (Vector, BM25, Hybrid RRF, and optional Rerank)."""
    if not store.records:
        raise ValueError("Vector store is empty. Run Phase 1 ingestion first.")

    q_vecs, embed_provider, embed_model = embed_texts([question], config)
    q_vec = q_vecs[0]
    query_2d = store.project_point(q_vec)

    pool_size = min(len(store.records), max(candidate_pool, top_k + 4))

    # Step 5: Meaning-based vector search (plain linear scan)
    vector_results = store.search(q_vec, top_k=pool_size)

    # Step 6: Keyword BM25 search + Hybrid RRF merger
    bm25_index = BM25Index(store.records)
    bm25_results = bm25_index.search(question, top_k=pool_size)
    hybrid_results = reciprocal_rank_fusion(
        vector_results,
        bm25_results,
        k=60,
        vector_weight=0.5,
        top_k=pool_size,
    )

    # Select which retrieval lane feeds Step 7 / Step 8
    mode = search_mode.lower().strip()
    if mode == "vector":
        base_candidates = vector_results
    elif mode == "bm25":
        base_candidates = bm25_results
    else:
        mode = "hybrid"
        base_candidates = hybrid_results

    # Step 7: Optional second-stage reranking
    rerank_info: Dict[str, Any] = {"mode_used": "off", "comparison": []}
    if use_reranker:
        reranked = rerank_candidates(
            question,
            base_candidates,
            reranker_type=reranker_type,
            config=config,
            top_k=top_k,
        )
        selected = reranked["results"]
        rerank_info = {
            "mode_used": reranked["mode_used"],
            "comparison": reranked["comparison"],
        }
    else:
        selected = base_candidates[:top_k]

    best_vector_score = vector_results[0]["vector_score"] if vector_results else 0.0
    best_bm25_score = bm25_results[0]["bm25_score"] if bm25_results else 0.0

    # Strong exact identifier match check prevents false abstention on exact part numbers
    has_strong_exact_match = any(
        any(ch.isdigit() for ch in term) and len(term) >= 4
        for term in (bm25_results[0].get("matched_terms", []) if bm25_results else [])
    ) and best_bm25_score >= 3.5

    return {
        "embed_provider": embed_provider,
        "embed_model": embed_model,
        "query_vector_preview": [round(x, 4) for x in q_vec[:12]],
        "query_vector_dim": len(q_vec),
        "query_2d": query_2d,
        "vector_results": vector_results[: max(8, top_k)],
        "bm25_results": bm25_results[: max(8, top_k)],
        "hybrid_results": hybrid_results[: max(8, top_k)],
        "all_hybrid_count": len(hybrid_results),
        "all_hybrid": hybrid_results,
        "selected": selected,
        "rerank": rerank_info,
        "search_mode": mode,
        "best_vector_score": round(best_vector_score, 4),
        "best_bm25_score": round(best_bm25_score, 4),
        "has_strong_exact_match": has_strong_exact_match,
    }


def answer_question(
    question: str,
    config: RAGConfig,
    *,
    store: Optional[VectorStore] = None,
    search_mode: str = "hybrid",
    top_k: int = 4,
    use_reranker: bool = True,
    reranker_type: str = "feature",
    threshold_enabled: bool = True,
    threshold: float = 0.35,
    prompt_mode: str = "strict",
    bury_in_middle: bool = False,
    include_closed_book: bool = False,
    skip_generation: bool = False,
) -> Dict[str, Any]:
    """Run full Phase 2 query pipeline (Steps 5 through 10)."""
    t0 = time.perf_counter()
    if store is None:
        store = VectorStore()
        if not store.load():
            ingest_library(config)
            store.load()

    staleness = store.check_staleness()
    retrieval = retrieve_only(
        question,
        store,
        config,
        search_mode=search_mode,
        top_k=top_k,
        use_reranker=use_reranker,
        reranker_type=reranker_type,
    )

    best_vec = retrieval["best_vector_score"]
    # Step 10: "I Don't Know" Confidence Exit
    # Pass if best vector similarity clears threshold OR BM25 found a strong exact code match
    passed_confidence = (best_vec >= threshold) or (
        retrieval["search_mode"] in {"hybrid", "bm25"} and retrieval["has_strong_exact_match"]
    )
    should_abstain = threshold_enabled and (not passed_confidence)

    threshold_check = {
        "enabled": threshold_enabled,
        "threshold": round(threshold, 3),
        "best_vector_score": best_vec,
        "best_bm25_score": retrieval["best_bm25_score"],
        "has_strong_exact_match": retrieval["has_strong_exact_match"],
        "passed": passed_confidence,
        "abstained": should_abstain,
    }

    prompt_bundle = build_prompt(
        question,
        retrieval["selected"],
        prompt_mode=prompt_mode,
        bury_in_middle=bury_in_middle,
    )

    answer_text = ""
    gen_provider = "none"
    gen_model = "none"
    citations: List[Dict[str, Any]] = []

    if should_abstain:
        answer_text = (
            f"I couldn't find a reliable answer to that question in the indexed library. "
            f"(Step 10 Safety Exit: best similarity score was {best_vec:.2f}, which is below "
            f"the minimum confidence threshold of {threshold:.2f}. Toggle the threshold OFF "
            f"to see what the model guesses without this guardrail!)"
        )
        gen_provider = "threshold-gate"
        gen_model = "abstention-rule"
    elif not skip_generation:
        answer_text, gen_provider, gen_model = generate_text(
            prompt_bundle["system_prompt"],
            prompt_bundle["user_prompt"],
            config,
            passages=prompt_bundle["ordered_passages"],
            question=question,
            prompt_mode=prompt_mode,
            bury_in_middle=bury_in_middle,
        )
        citations = _extract_citations(answer_text, prompt_bundle["ordered_passages"])

    closed_book_answer = None
    if include_closed_book and not skip_generation:
        cb_prompt = build_prompt(question, [], prompt_mode="closed_book")
        closed_book_answer, _cb_p, _cb_m = generate_text(
            cb_prompt["system_prompt"],
            cb_prompt["user_prompt"],
            config,
            passages=[],
            question=question,
            prompt_mode="closed_book",
        )

    warnings = _detect_failure_warnings(
        question=question,
        selected=prompt_bundle["ordered_passages"],
        all_hybrid=retrieval["all_hybrid"],
        top_k=top_k,
        threshold_check=threshold_check,
        bury_in_middle=bury_in_middle,
        buried_position=prompt_bundle["buried_position"],
        store_settings=store.meta.get("settings", {}),
        staleness=staleness,
        prompt_mode=prompt_mode,
        search_mode=retrieval["search_mode"],
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "question": question,
        "elapsed_ms": elapsed_ms,
        "search_mode": retrieval["search_mode"],
        "top_k": top_k,
        "embed_provider": retrieval["embed_provider"],
        "embed_model": retrieval["embed_model"],
        "gen_provider": gen_provider,
        "gen_model": gen_model,
        "query_vector_preview": retrieval["query_vector_preview"],
        "query_vector_dim": retrieval["query_vector_dim"],
        "query_2d": retrieval["query_2d"],
        "vector_results": retrieval["vector_results"],
        "bm25_results": retrieval["bm25_results"],
        "hybrid_results": retrieval["hybrid_results"],
        "rerank": retrieval["rerank"],
        "selected_passages": [
            {
                "tag": f"S{i}",
                "chunk_id": p["chunk_id"],
                "source": p["source"],
                "text": p["text"],
                "start_char": p["start_char"],
                "end_char": p["end_char"],
                "metadata": p["metadata"],
                "vector_score": p.get("vector_score"),
                "bm25_score": p.get("bm25_score"),
                "hybrid_score": p.get("hybrid_score"),
                "rerank_score": p.get("rerank_score"),
                "rank_delta": p.get("rank_delta"),
            }
            for i, p in enumerate(prompt_bundle["ordered_passages"], start=1)
        ],
        "threshold_check": threshold_check,
        "exact_prompt": prompt_bundle["full_prompt"],
        "prompt_tokens_approx": prompt_bundle["approx_tokens"],
        "prompt_chars": prompt_bundle["char_count"],
        "buried_position": prompt_bundle["buried_position"],
        "answer": answer_text,
        "citations": citations,
        "closed_book_answer": closed_book_answer,
        "warnings": warnings,
        "staleness": staleness,
    }
