"""Step 11 CLI Walkthrough: 25-Question Split Evaluation Scorecard.

Grades Retrieval and Generation separately so you always know which half broke!

Run:
    python steps/07_evaluate_rag.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import RAGConfig
from rag.evaluator import run_evaluation
from rag.pipeline import ingest_library
from rag.vector_store import VectorStore


def main() -> None:
    cfg = RAGConfig()
    store = VectorStore()
    if not store.load():
        ingest_library(cfg)
        store.load()

    print("=" * 72)
    print("STEP 11: 25-QUESTION SPLIT EVALUATION SCORECARD")
    print("=" * 72)

    report = run_evaluation(
        cfg,
        store=store,
        search_mode="hybrid",
        top_k=4,
        use_reranker=True,
        threshold_enabled=True,
        threshold=0.35,
    )

    print(
        f"RETRIEVAL GRADE : {report['retrieval_score_pct']}% "
        f"({report['retrieval_passes']}/{report['total_questions']}) | MRR={report['mrr']}"
    )
    print(
        f"GENERATION GRADE: {report['generation_score_pct']}% "
        f"({report['generation_passes']}/{report['total_questions']})"
    )
    print(f"VERDICTS        : {report['verdict_counts']}\n")

    print(f"{'ID':<4} {'RET':<5} {'GEN':<5} {'RANK':<5} {'SCORE':<6} {'VERDICT':<20} QUESTION")
    print("-" * 92)
    for row in report["results"]:
        r_flag = "PASS" if row["retrieval_pass"] else "FAIL"
        g_flag = "PASS" if row["generation_pass"] else "FAIL"
        rk = f"#{row['rank_found']}" if row["rank_found"] else "-"
        print(
            f"{row['id']:<4} {r_flag:<5} {g_flag:<5} {rk:<5} "
            f"{row['best_vector_score']:<6.2f} {row['verdict']:<20} {row['question'][:40]}"
        )


if __name__ == "__main__":
    main()
