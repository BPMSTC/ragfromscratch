"""Step 6 (Part B): Hybrid Search via Reciprocal Rank Fusion (RRF).

Merges:
  - Vector (meaning-based cosine similarity) rankings
  - BM25 (exact keyword) rankings

Formula (no fragile score normalization required!):
    RRF_score(doc) = alpha / (k + rank_vector) + (1 - alpha) / (k + rank_bm25)

Using `k = 60` is the classic standard from Cormack et al. (2009), keeping the
first few ranks impactful while rewarding chunks that score well in BOTH systems.
"""

from __future__ import annotations

from typing import List, Dict, Any


def reciprocal_rank_fusion(
    vector_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    *,
    k: int = 60,
    vector_weight: float = 0.5,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Fuse vector and BM25 ranked lists and preserve individual ranks for inspection."""
    bm25_weight = 1.0 - vector_weight
    merged: Dict[str, Dict[str, Any]] = {}

    for rank, item in enumerate(vector_results, start=1):
        cid = item["chunk_id"]
        merged[cid] = {
            **item,
            "vector_rank": rank,
            "vector_score": item.get("vector_score", 0.0),
            "bm25_rank": None,
            "bm25_score": 0.0,
            "matched_terms": [],
            "hybrid_score": vector_weight / (k + rank),
        }

    for rank, item in enumerate(bm25_results, start=1):
        cid = item["chunk_id"]
        # Only add BM25 rank contribution if BM25 actually matched at least one term
        has_match = item.get("bm25_score", 0.0) > 0.0
        contrib = (bm25_weight / (k + rank)) if has_match else 0.0

        if cid in merged:
            merged[cid]["bm25_rank"] = rank if has_match else None
            merged[cid]["bm25_score"] = item.get("bm25_score", 0.0)
            merged[cid]["matched_terms"] = item.get("matched_terms", [])
            merged[cid]["hybrid_score"] += contrib
        else:
            merged[cid] = {
                **item,
                "vector_rank": None,
                "vector_score": 0.0,
                "bm25_rank": rank if has_match else None,
                "bm25_score": item.get("bm25_score", 0.0),
                "matched_terms": item.get("matched_terms", []),
                "hybrid_score": contrib,
            }

    ranked = list(merged.values())
    # Scale RRF into a friendlier readable range (multiply by 100) while preserving exact order
    for item in ranked:
        item["rrf_raw"] = round(item["hybrid_score"], 6)
        item["hybrid_score"] = round(item["hybrid_score"] * 100.0, 3)
        item["score"] = item["hybrid_score"]

    ranked.sort(key=lambda x: (x["rrf_raw"], x.get("bm25_score", 0.0)), reverse=True)
    for rank, item in enumerate(ranked, start=1):
        item["hybrid_rank"] = rank

    return ranked[: max(1, top_k)]
