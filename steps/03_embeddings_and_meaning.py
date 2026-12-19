"""Step 3 CLI Walkthrough: Embeddings (Turn Meaning Into Coordinates).

Proves that an embedding is literally just a list of floating-point numbers,
and shows cosine similarity scoring synonym pairs high even with zero shared words!

Run:
    python steps/03_embeddings_and_meaning.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import RAGConfig, resolve_active_provider
from rag.providers import embed_texts
from rag.similarity import cosine_similarity, dot_product, euclidean_distance


def main() -> None:
    cfg = RAGConfig()
    print("=" * 72)
    print(f"STEP 3: EMBEDDINGS & MEANING COORDINATES (provider={resolve_active_provider(cfg)})")
    print("=" * 72)

    pairs = [
        ("How do I reset my password?", "I forgot my login"),
        ("How do I reset my password?", "Where are LiPo batteries stored?"),
        ("What voltage is part ZX-4821?", "What voltage is part ZX-4812?"),
        ("This sensor is broken", "The component is defective"),
    ]

    all_texts = [t for p in pairs for t in p]
    vectors, provider, model = embed_texts(all_texts, cfg)
    print(f"Provider: {provider} | Model: {model} | Vector dimensions: {len(vectors[0])}\n")

    print("Sample raw numbers for first sentence (\"How do I reset my password?\"):")
    preview = ", ".join(f"{x:+.4f}" for x in vectors[0][:12])
    print(f"  [{preview}, ... ({len(vectors[0]) - 12} more floats)]\n")

    print("Sentence-Pair Meaning Comparison (Cosine Similarity: -1.0 opposite -> +1.0 identical):")
    for i, (a, b) in enumerate(pairs):
        va, vb = vectors[i * 2], vectors[i * 2 + 1]
        cos = cosine_similarity(va, vb)
        dot = dot_product(va, vb)
        dist = euclidean_distance(va, vb)
        bar = "#" * max(0, int(cos * 24))
        print(f"  A: \"{a}\"")
        print(f"  B: \"{b}\"")
        print(f"     Cosine = {cos:+.3f} [{bar:<24}]  (dot={dot:+.3f}, dist={dist:.3f})\n")

    print("Look at pair 3 (ZX-4821 vs ZX-4812): dangerously close in meaning space!")
    print("That's why Step 6 adds BM25 keyword search alongside embeddings.")


if __name__ == "__main__":
    main()
