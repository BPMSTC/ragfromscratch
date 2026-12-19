"""Step 5, 6 & 7 CLI Walkthrough: Hybrid Search (BM25 + Vector) & Reranking.

Demonstrates:
  - A synonym query where Vector Search wins ("I forgot my login")
  - An exact part-number query where BM25 rescues Vector Search ("ZX-4821")
  - Before-and-after Reranking arrows (▲ moved up, ▼ moved down)

Run:
    python steps/05_hybrid_and_rerank.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import RAGConfig
from rag.pipeline import ingest_library, retrieve_only
from rag.vector_store import VectorStore


def _print_query_demo(question: str, store: VectorStore, cfg: RAGConfig) -> None:
    print(f"\n{'-' * 72}")
    print(f"QUERY: \"{question}\"")
    print(f"{'-' * 72}")
    res = retrieve_only(question, store, cfg, search_mode="hybrid", top_k=5, use_reranker=True)

    print("\n  [BM25 KEYWORD]        | [VECTOR MEANING]       | [HYBRID MERGED (RRF)]")
    print("  ----------------------+------------------------+-----------------------")
    for i in range(4):
        b = res["bm25_results"][i] if i < len(res["bm25_results"]) else None
        v = res["vector_results"][i] if i < len(res["vector_results"]) else None
        h = res["hybrid_results"][i] if i < len(res["hybrid_results"]) else None
        b_txt = f"{b['chunk_id'][:14]:<14} {b['bm25_score']:5.2f}" if b else ""
        v_txt = f"{v['chunk_id'][:14]:<14} {v['vector_score']:6.3f}" if v else ""
        h_txt = f"{h['chunk_id'][:14]:<14} {h['hybrid_score']:5.2f}" if h else ""
        print(f"  {b_txt:<21} | {v_txt:<22} | {h_txt:<21}")

    print("\n  [STEP 7: BEFORE -> AFTER RERANKING]")
    for row in res["rerank"]["comparison"][:5]:
        delta = row["rank_delta"]
        arrow = f"UP +{delta}" if delta > 0 else (f"DN {delta}" if delta < 0 else "   =0")
        print(
            f"    #{row['rank_after']} (was #{row['rank_before']}, {arrow}) "
            f"score={row['rerank_score']:5.2f}  {row['chunk_id']}  [{'; '.join(row['reasons'][:2])}]"
        )


def main() -> None:
    cfg = RAGConfig()
    store = VectorStore()
    if not store.load():
        ingest_library(cfg)
        store.load()

    print("=" * 72)
    print("STEPS 5, 6 & 7: VECTOR vs. BM25 vs. HYBRID SEARCH + RERANKING")
    print("=" * 72)

    _print_query_demo("I forgot my login — how do I regain access?", store, cfg)
    _print_query_demo("What voltage and shelf bay is part ZX-4821?", store, cfg)


if __name__ == "__main__":
    main()
