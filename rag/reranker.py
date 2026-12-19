"""Step 7: Reranking — A Second, Pickier Judge.

First-stage retrieval (vector + BM25) is fast and rough, like skimming book spines.
A reranker reads the top candidates side-by-side against the exact question and
reorders them more carefully, reporting `rank_before`, `rank_after`, and `rank_delta`
so students can see green ▲ (moved up) and red ▼ (moved down) arrows.

Two zero-bloat modes (no 2 GB PyTorch download required!):
  1. `feature`: Fast precision cross-feature reranker (sentence-level query coverage,
     exact alphanumeric code verification, phrase proximity, and freshness check).
  2. `llm`: Uses the active Ollama / Gemini / OpenAI chat model as a judge scoring
     each passage 0–10 for direct answerability.
"""

from __future__ import annotations

import json
import re
from typing import List, Dict, Any

from rag.bm25 import tokenize
from rag.config import RAGConfig, resolve_active_provider
from rag.providers import generate_text


def _feature_rerank_score(question: str, chunk: Dict[str, Any]) -> tuple[float, List[str]]:
    """Compute a fine-grained relevance score (0–10 scale) with human-readable reasons."""
    q_lower = question.lower()
    text = chunk["text"]
    t_lower = text.lower()
    reasons: List[str] = []

    q_tokens = tokenize(question)
    if not q_tokens:
        return 0.0, ["Empty query tokens"]

    # 1. Token coverage (fraction of query words present in the passage)
    t_set = set(tokenize(text))
    hits = [tok for tok in q_tokens if tok in t_set]
    coverage = len(hits) / len(set(q_tokens))
    score = coverage * 4.5
    if coverage >= 0.6:
        reasons.append(f"High word coverage ({len(hits)}/{len(set(q_tokens))})")

    # 2. Exact code / identifier verification (e.g., ZX-4821, 10-152-178, LR-9)
    codes = [tok for tok in q_tokens if any(ch.isdigit() for ch in tok)]
    if codes:
        code_hits = [c for c in codes if c in t_lower]
        if code_hits:
            score += 3.2 * (len(code_hits) / len(codes))
            reasons.append(f"Exact code match: {', '.join(c.upper() for c in code_hits)}")
        else:
            score -= 1.8
            reasons.append("Missing requested code/number")

    # 3. Best single-sentence density (rewards passages where terms appear together)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    best_sent_ratio = 0.0
    for s in sentences:
        s_toks = set(tokenize(s))
        if not s_toks:
            continue
        ratio = len(set(q_tokens) & s_toks) / len(set(q_tokens))
        if ratio > best_sent_ratio:
            best_sent_ratio = ratio
    score += best_sent_ratio * 2.2
    if best_sent_ratio >= 0.5:
        reasons.append("Concentrated answer sentence")

    # 4. Bigram phrase proximity bonus
    raw_q_words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", q_lower)
    bigrams = [f"{raw_q_words[i]} {raw_q_words[i+1]}" for i in range(len(raw_q_words) - 1)]
    phrase_hits = [bg for bg in bigrams if len(bg) >= 7 and bg in t_lower]
    if phrase_hits:
        score += min(1.5, 0.75 * len(phrase_hits))
        reasons.append(f"Exact phrase: '{phrase_hits[0]}'")

    # 5. Small tie-breaker nudge using initial semantic score
    base_vec = float(chunk.get("vector_score", 0.0))
    score += base_vec * 1.1

    # 6. Penalize clearly outdated/superseded policy docs unless query explicitly mentions old year
    if chunk.get("metadata", {}).get("is_outdated") and "2025" not in q_lower and "outdated" not in q_lower:
        score -= 1.6
        reasons.append("Outdated/superseded penalty (-1.6)")

    return round(max(0.0, min(10.0, score)), 3), (reasons or ["General topical similarity"])


def _llm_rerank(question: str, candidates: List[Dict[str, Any]], config: RAGConfig) -> List[Dict[str, Any]]:
    """Ask the active live LLM to score each candidate passage 0–10 for answerability."""
    numbered = []
    for i, c in enumerate(candidates, start=1):
        snippet = c["text"][:450].replace("\n", " ")
        numbered.append(f"[{i}] ({c['source']}) {snippet}")

    system_prompt = (
        "You are a strict search reranker. Given a question and numbered passages, "
        "return ONLY a JSON array of objects like [{\"id\": 1, \"score\": 8, \"reason\": \"...\"}], "
        "scoring each passage from 0 (irrelevant) to 10 (directly answers the question)."
    )
    user_prompt = f"Question: {question}\n\nPassages:\n" + "\n".join(numbered)

    raw, _provider, _model = generate_text(system_prompt, user_prompt, config, question=question)
    # Extract JSON array even if wrapped in markdown fences
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    parsed = json.loads(match.group(0)) if match else []
    score_map = {int(item["id"]): item for item in parsed if "id" in item and "score" in item}

    reranked = []
    for i, c in enumerate(candidates, start=1):
        info = score_map.get(i, {})
        sc = float(info.get("score", 0.0))
        reason = str(info.get("reason", "LLM judge score"))
        reranked.append({**c, "rerank_score": round(sc, 3), "rerank_reasons": [reason]})
    return reranked


def rerank_candidates(
    question: str,
    candidates: List[Dict[str, Any]],
    *,
    reranker_type: str = "feature",
    config: RAGConfig | None = None,
    top_k: int | None = None,
) -> Dict[str, Any]:
    """Rerank candidates and return before/after rankings with movement deltas."""
    if not candidates:
        return {"mode_used": reranker_type, "results": [], "comparison": []}

    before_rank_map = {c["chunk_id"]: idx for idx, c in enumerate(candidates, start=1)}
    mode_used = reranker_type

    scored: List[Dict[str, Any]]
    if reranker_type == "llm" and config is not None and resolve_active_provider(config) != "demo":
        try:
            scored = _llm_rerank(question, candidates, config)
            mode_used = f"llm ({resolve_active_provider(config)})"
        except Exception:
            # Graceful fallback to deterministic feature reranker if LLM JSON parsing fails
            scored = []
            for c in candidates:
                rs, reasons = _feature_rerank_score(question, c)
                scored.append({**c, "rerank_score": rs, "rerank_reasons": reasons})
            mode_used = "feature (llm fallback)"
    else:
        scored = []
        for c in candidates:
            rs, reasons = _feature_rerank_score(question, c)
            scored.append({**c, "rerank_score": rs, "rerank_reasons": reasons})
        mode_used = "feature"

    scored.sort(key=lambda x: (x["rerank_score"], x.get("hybrid_score", x.get("score", 0.0))), reverse=True)

    comparison: List[Dict[str, Any]] = []
    for new_rank, item in enumerate(scored, start=1):
        old_rank = before_rank_map[item["chunk_id"]]
        delta = old_rank - new_rank  # Positive = moved UP in ranking
        item["rank_before"] = old_rank
        item["rank_after"] = new_rank
        item["rank_delta"] = delta
        item["score"] = item["rerank_score"]
        comparison.append(
            {
                "chunk_id": item["chunk_id"],
                "source": item["source"],
                "preview": item["text"][:110].replace("\n", " "),
                "rank_before": old_rank,
                "rank_after": new_rank,
                "rank_delta": delta,
                "rerank_score": item["rerank_score"],
                "reasons": item["rerank_reasons"],
            }
        )

    final_results = scored[:top_k] if top_k is not None else scored
    return {
        "mode_used": mode_used,
        "results": final_results,
        "comparison": comparison,
    }
