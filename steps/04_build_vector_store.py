"""Step 4 CLI Walkthrough: Build the Plain-List Vector Catalog (Phase 1 Ingestion).

Saves chunks + vectors + metadata + file hashes to `data/vector_store.json` and
checks index staleness.

Run:
    python steps/04_build_vector_store.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import RAGConfig, VECTOR_STORE_PATH
from rag.pipeline import ingest_library
from rag.vector_store import VectorStore


def main() -> None:
    cfg = RAGConfig()
    print("=" * 72)
    print("STEP 4: BUILD THE VECTOR STORE (PHASE 1 — PREPARING THE LIBRARY)")
    print("=" * 72)

    summary = ingest_library(cfg, clean_enabled=True, strategy="paragraph", chunk_size=480, chunk_overlap=80)
    meta = summary["meta"]
    print(f"Indexed {summary['documents_processed']} documents -> {summary['chunks_created']} chunks in {summary['elapsed_ms']} ms")
    print(f"Provider: {meta['provider']} | Model: {meta['embed_model']} | Dimensions: {meta['dimensions']}")
    print(f"Saved human-readable catalog to: {VECTOR_STORE_PATH}\n")

    store = VectorStore()
    store.load()
    print("First 3 catalog entries (notice metadata stored alongside the vector):")
    for rec in store.records[:3]:
        vec_head = ", ".join(f"{x:+.3f}" for x in rec["embedding"][:6])
        print(f"  - {rec['chunk_id']} | source={rec['source']} | date={rec['metadata']['effective_date']}")
        print(f"    vector=[{vec_head}, ...]  text=\"{rec['text'][:70].replace(chr(10), ' ')}...\"")

    staleness = store.check_staleness()
    print(f"\nStaleness check: is_stale={staleness['is_stale']} ({staleness['reason']})")


if __name__ == "__main__":
    main()
