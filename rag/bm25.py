"""Step 6 (Part A): Okapi BM25 Keyword Search From Scratch (the 1994 Algorithm!).

Why RAG pipelines still need BM25 alongside embeddings:
  - Semantic embeddings understand that "broken" ≈ "defective" and "login" ≈ "credential".
  - BUT embeddings are fuzzy and often blur exact identifiers like `ZX-4821` vs `ZX-4812`
    or course codes `10-152-178` vs `10-152-160`.
  - BM25 rewards rare exact term matches (IDF) while keeping long documents from
    unfairly dominating (length normalization).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Dict, Any

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "my", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with", "you",
    "your", "can", "could", "would", "should", "tell", "me", "please",
}

# Keeps hyphenated codes like "zx-4821", "10-152-178", "e-stop-7", "lr-9" intact!
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    """Tokenize text while preserving exact alphanumeric codes and part numbers."""
    tokens = TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


class BM25Index:
    """Minimal, readable Okapi BM25 index (k1=1.5, b=0.75)."""

    def __init__(self, records: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.records = records
        self.k1 = k1
        self.b = b
        self.n_docs = len(records)
        self.doc_tokens: List[List[str]] = [tokenize(r["text"]) for r in records]
        self.doc_freqs: List[Counter] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lengths: List[int] = [len(toks) for toks in self.doc_tokens]
        self.avg_dl = (sum(self.doc_lengths) / self.n_docs) if self.n_docs else 1.0

        # Document frequency per term
        self.df: Counter = Counter()
        for freqs in self.doc_freqs:
            for term in freqs.keys():
                self.df[term] += 1

    def idf(self, term: str) -> float:
        """Inverse Document Frequency: rare exact codes get much higher weight."""
        freq = self.df.get(term, 0)
        return math.log(((self.n_docs - freq + 0.5) / (freq + 0.5)) + 1.0)

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Score every chunk with BM25 and return top_k ranked results."""
        if not self.records:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            q_tokens = tokenize(query, drop_stopwords=False)

        scored: List[Dict[str, Any]] = []
        for idx, rec in enumerate(self.records):
            freqs = self.doc_freqs[idx]
            dl = self.doc_lengths[idx]
            score = 0.0
            matched_terms: List[str] = []

            for term in q_tokens:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                term_idf = self.idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1e-6)))
                term_score = term_idf * ((tf * (self.k1 + 1.0)) / denom)
                # Boost exact code matches containing digits (e.g. ZX-4821, 10-152-178)
                if any(ch.isdigit() for ch in term) and ("-" in term or len(term) >= 3):
                    term_score *= 1.65
                score += term_score
                if term not in matched_terms:
                    matched_terms.append(term)

            scored.append(
                {
                    "chunk_id": rec["chunk_id"],
                    "source": rec["source"],
                    "text": rec["text"],
                    "start_char": rec["start_char"],
                    "end_char": rec["end_char"],
                    "metadata": rec["metadata"],
                    "bm25_score": round(score, 4),
                    "score": round(score, 4),
                    "matched_terms": matched_terms,
                }
            )

        scored.sort(key=lambda x: x["bm25_score"], reverse=True)
        for rank, item in enumerate(scored, start=1):
            item["bm25_rank"] = rank
        return scored[: max(1, top_k)]
