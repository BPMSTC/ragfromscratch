"""Step 11: Split Evaluation Harness (Retrieval Grade vs. Generation Grade).

Why splitting the grade matters:
  When a RAG app gives a wrong answer, students need to know *which half broke*:
    - Retrieval Miss : The right chunk never made it into Top-K!
    - Generation Miss: The right chunk WAS retrieved, yet the answer missed the fact.
    - False Guess    : The question was unanswerable, yet the system refused to say "I don't know".
    - Both Passed    : The right chunk was found AND the answer stated the truth with citations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List, Optional

from rag.config import EVAL_DIR, RAGConfig
from rag.pipeline import answer_question
from rag.vector_store import VectorStore

DEFAULT_EVAL_PATH = EVAL_DIR / "questions.json"


def load_eval_questions(path: Path = DEFAULT_EVAL_PATH) -> List[Dict[str, Any]]:
    """Load the hand-crafted benchmark questions."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_evaluation(
    config: RAGConfig,
    *,
    store: Optional[VectorStore] = None,
    search_mode: str = "hybrid",
    top_k: int = 4,
    use_reranker: bool = True,
    threshold_enabled: bool = True,
    threshold: float = 0.35,
    prompt_mode: str = "strict",
    eval_path: Path = DEFAULT_EVAL_PATH,
) -> Dict[str, Any]:
    """Run the 25-question benchmark and return two separate grades."""
    questions = load_eval_questions(eval_path)
    if store is None:
        store = VectorStore()
        store.load()

    rows: List[Dict[str, Any]] = []
    retrieval_passes = 0
    generation_passes = 0
    answerable_count = 0
    unanswerable_count = 0
    abstention_passes = 0

    mrr_sum = 0.0
    verdict_counts: Dict[str, int] = {
        "Both Passed": 0,
        "Retrieval Miss": 0,
        "Generation Miss": 0,
        "False Guess": 0,
        "Correct Abstention": 0,
    }

    for item in questions:
        q_text = item["question"]
        expected_abstain = bool(item.get("expected_abstain", False))
        expected_sources = item.get("expected_sources", [])
        expected_terms = [t.lower() for t in item.get("expected_answer_terms", [])]

        res = answer_question(
            q_text,
            config,
            store=store,
            search_mode=search_mode,
            top_k=top_k,
            use_reranker=use_reranker,
            threshold_enabled=threshold_enabled,
            threshold=threshold,
            prompt_mode=prompt_mode,
        )

        abstained = res["threshold_check"]["abstained"] or (
            "couldn't find" in res["answer"].lower() and expected_abstain
        )

        if expected_abstain:
            unanswerable_count += 1
            retrieval_ok = abstained
            generation_ok = abstained
            if abstained:
                abstention_passes += 1
                retrieval_passes += 1
                generation_passes += 1
                verdict = "Correct Abstention"
                diagnosis = (
                    f"Best vector score {res['threshold_check']['best_vector_score']:.2f} "
                    f"blocked below threshold {threshold:.2f}."
                )
            else:
                verdict = "False Guess"
                diagnosis = (
                    f"Expected 'I don't know', but score {res['threshold_check']['best_vector_score']:.2f} "
                    f"slipped past threshold {threshold:.2f}."
                )
            rank_found = None
        else:
            answerable_count += 1
            selected = res["selected_passages"]
            # Check if any selected chunk comes from the expected source AND carries at least one key term
            rank_found = None
            for idx, p in enumerate(selected, start=1):
                src_ok = (not expected_sources) or (p["source"] in expected_sources)
                text_low = p["text"].lower()
                terms_hit = sum(1 for t in expected_terms if t in text_low)
                if src_ok and terms_hit >= 1:
                    rank_found = idx
                    break

            retrieval_ok = rank_found is not None
            if retrieval_ok:
                retrieval_passes += 1
                mrr_sum += 1.0 / rank_found

            ans_low = res["answer"].lower()
            matched_ans_terms = [t for t in expected_terms if t in ans_low]
            required_hits = 1 if len(expected_terms) <= 2 else 2
            generation_ok = (not res["threshold_check"]["abstained"]) and (len(matched_ans_terms) >= required_hits)
            if generation_ok:
                generation_passes += 1

            if retrieval_ok and generation_ok:
                verdict = "Both Passed"
                diagnosis = f"Found at rank #{rank_found}; answer included {', '.join(matched_ans_terms)}."
            elif not retrieval_ok:
                verdict = "Retrieval Miss"
                diagnosis = (
                    "Right chunk did not reach Top-K"
                    + (f" (threshold blocked at {res['threshold_check']['best_vector_score']:.2f})." if res["threshold_check"]["abstained"] else ".")
                )
            else:
                verdict = "Generation Miss"
                missing = [t for t in expected_terms if t not in ans_low]
                diagnosis = f"Retrieved at rank #{rank_found}, but answer missed: {', '.join(missing[:3])}."

        verdict_counts[verdict] += 1
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": q_text,
                "expected_abstain": expected_abstain,
                "expected_answer_summary": item.get("expected_answer_summary", ""),
                "retrieval_pass": retrieval_ok,
                "generation_pass": generation_ok,
                "rank_found": rank_found,
                "best_vector_score": res["threshold_check"]["best_vector_score"],
                "verdict": verdict,
                "diagnosis": diagnosis,
                "answer_preview": res["answer"][:200].replace("\n", " "),
            }
        )

    total = len(questions)
    retrieval_pct = round((retrieval_passes / total) * 100, 1) if total else 0.0
    generation_pct = round((generation_passes / total) * 100, 1) if total else 0.0
    mrr = round(mrr_sum / max(1, answerable_count), 3)

    return {
        "total_questions": total,
        "answerable_count": answerable_count,
        "unanswerable_count": unanswerable_count,
        "retrieval_passes": retrieval_passes,
        "retrieval_score_pct": retrieval_pct,
        "generation_passes": generation_passes,
        "generation_score_pct": generation_pct,
        "abstention_passes": abstention_passes,
        "mrr": mrr,
        "settings": {
            "search_mode": search_mode,
            "top_k": top_k,
            "use_reranker": use_reranker,
            "threshold_enabled": threshold_enabled,
            "threshold": threshold,
            "prompt_mode": prompt_mode,
            "chunk_settings": store.meta.get("settings", {}),
        },
        "verdict_counts": verdict_counts,
        "results": rows,
    }
