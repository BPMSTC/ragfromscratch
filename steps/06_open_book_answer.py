"""Step 8, 9 & 10 CLI Walkthrough: Exact Prompt, Citations & "I Don't Know" Exit.

Shows:
  1. The exact, complete prompt handed to the AI (copy-and-paste demystified!)
  2. Open-Book (RAG) answer with citations vs. Closed-Book (No RAG) answer
  3. Step 10 Safety Exit refusing to guess on an out-of-scope question

Run:
    python steps/06_open_book_answer.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import RAGConfig
from rag.pipeline import answer_question, ingest_library
from rag.vector_store import VectorStore


def main() -> None:
    cfg = RAGConfig()
    store = VectorStore()
    if not store.load():
        ingest_library(cfg)
        store.load()

    print("=" * 72)
    print("STEPS 8, 9 & 10: EXACT PROMPT, CITATIONS & 'I DON'T KNOW' EXIT")
    print("=" * 72)

    q1 = "Which port must local HTTP dev servers bind to under the Northstar Green Compute Charter?"
    res = answer_question(
        q1,
        cfg,
        store=store,
        search_mode="hybrid",
        top_k=3,
        include_closed_book=True,
    )
    print(f"\n>>> QUESTION 1 (Counter-Memory Trap): \"{q1}\"")
    print("\n--- STEP 8: EXACT PROMPT (truncated preview of first 950 chars) ---")
    print(res["exact_prompt"][:950] + ("\n... [truncated]" if len(res["exact_prompt"]) > 950 else ""))
    print(f"\n--- STEP 9: OPEN-BOOK ANSWER ({res['gen_provider']} / {res['gen_model']}) ---")
    print(res["answer"])
    print("\n--- CITATIONS USED ---")
    for c in res["citations"]:
        print(f"  [{c['tag']}] {c['source']} ({c['chunk_id']}) — {c['preview'][:80]}...")
    print("\n--- CLOSED-BOOK ANSWER (NO RAG) ---")
    print(res["closed_book_answer"])

    q2 = "Does the campus cafeteria serve gluten-free pepperoni pizza on Fridays?"
    res2 = answer_question(q2, cfg, store=store, threshold_enabled=True, threshold=0.35)
    print(f"\n{'=' * 72}")
    print(f">>> QUESTION 2 (Out-of-Scope): \"{q2}\"")
    print(
        f"    Best vector score: {res2['threshold_check']['best_vector_score']:.3f} "
        f"| Threshold: {res2['threshold_check']['threshold']:.3f} "
        f"| Abstained: {res2['threshold_check']['abstained']}"
    )
    print(f"    Answer: {res2['answer']}")


if __name__ == "__main__":
    main()
