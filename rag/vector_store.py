"""Step 4 & 5: Plain-List Vector Catalog + Exact Linear Search + Stale Index Check.

Saves every chunk alongside its embedding vector and metadata in a human-readable
JSON file (`data/vector_store.json`).

Search is intentionally a plain Python `for` loop comparing the question vector
against every stored chunk one-by-one using cosine similarity — proving that
vector search isn't magic! Production databases (FAISS, Chroma, pgvector) exist
to accelerate this exact same nearest-neighbor lookup at millions of vectors.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional

from rag.cleaner import file_sha256, list_library_files
from rag.config import VECTOR_STORE_PATH
from rag.similarity import cosine_similarity, project_to_2d, apply_pca_2d


class VectorStore:
    """Human-readable JSON-backed vector store with exact linear scan."""

    def __init__(self, path: Path = VECTOR_STORE_PATH):
        self.path = Path(path)
        self.records: List[Dict[str, Any]] = []
        self.meta: Dict[str, Any] = {}
        self.file_snapshot: Dict[str, Dict[str, Any]] = {}
        self.pca_model: Dict[str, Any] = {}
        self.coords_2d: List[Dict[str, Any]] = []

    def build(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: List[List[float]],
        *,
        provider: str,
        embed_model: str,
        file_snapshot: Dict[str, Dict[str, Any]],
        settings: Dict[str, Any],
    ) -> None:
        """Populate the catalog from chunked documents and their embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk count and embedding count must match.")

        self.records = []
        for chunk, vec in zip(chunks, embeddings):
            self.records.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "text": chunk["text"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "cut_mid_word": chunk.get("cut_mid_word", False),
                    "metadata": chunk["metadata"],
                    "embedding": [round(float(x), 6) for x in vec],
                }
            )

        coords, model = project_to_2d(embeddings)
        self.pca_model = model
        self.coords_2d = [
            {
                "chunk_id": rec["chunk_id"],
                "source": rec["source"],
                "x": x,
                "y": y,
                "is_outdated": bool(rec["metadata"].get("is_outdated", False)),
                "preview": rec["text"][:100].replace("\n", " "),
            }
            for rec, (x, y) in zip(self.records, coords)
        ]

        self.file_snapshot = file_snapshot
        self.meta = {
            "indexed_at": datetime.now(timezone.utc).isoformat(),
            "provider": provider,
            "embed_model": embed_model,
            "dimensions": len(embeddings[0]) if embeddings else 0,
            "num_chunks": len(self.records),
            "num_documents": len(file_snapshot),
            "settings": settings,
        }

    def save(self) -> None:
        """Write the vector catalog to disk as readable JSON."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": self.meta,
            "file_snapshot": self.file_snapshot,
            "pca_model": self.pca_model,
            "coords_2d": self.coords_2d,
            "records": self.records,
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> bool:
        """Load the vector catalog from disk. Returns False if missing."""
        if not self.path.exists():
            return False
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.meta = payload.get("meta", {})
        self.file_snapshot = payload.get("file_snapshot", {})
        self.pca_model = payload.get("pca_model", {})
        self.coords_2d = payload.get("coords_2d", [])
        self.records = payload.get("records", [])
        return True

    def project_point(self, vector: List[float]) -> Dict[str, float]:
        """Project a query vector onto the catalog's 2D Meaning Map."""
        x, y = apply_pca_2d(vector, self.pca_model)
        return {"x": x, "y": y}

    def search(self, query_vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """Brute-force exact nearest-neighbor search over every stored vector."""
        if not self.records:
            return []
        expected_dim = len(self.records[0]["embedding"])
        if len(query_vector) != expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: index has {expected_dim} dims, "
                f"but query vector has {len(query_vector)} dims. "
                "Please re-run Phase 1 Ingestion after changing embedding models!"
            )

        scored: List[Dict[str, Any]] = []
        # This plain `for` loop IS vector search at its core!
        for rec in self.records:
            score = cosine_similarity(query_vector, rec["embedding"])
            scored.append(
                {
                    "chunk_id": rec["chunk_id"],
                    "source": rec["source"],
                    "text": rec["text"],
                    "start_char": rec["start_char"],
                    "end_char": rec["end_char"],
                    "metadata": rec["metadata"],
                    "vector_score": round(score, 4),
                    "score": round(score, 4),
                }
            )

        scored.sort(key=lambda x: x["vector_score"], reverse=True)
        for rank, item in enumerate(scored, start=1):
            item["vector_rank"] = rank
        return scored[: max(1, top_k)]

    def check_staleness(self, current_files: Optional[List[Path]] = None) -> Dict[str, Any]:
        """Detect if documents changed, were added, or removed since last ingestion."""
        if not self.records:
            return {
                "is_stale": True,
                "reason": "Index has not been built yet.",
                "modified": [],
                "added": [],
                "removed": [],
            }

        files = list_library_files() if current_files is None else current_files
        current_map = {p.name: p for p in files}
        indexed_names = set(self.file_snapshot.keys())
        current_names = set(current_map.keys())

        added = sorted(current_names - indexed_names)
        removed = sorted(indexed_names - current_names)
        modified: List[str] = []

        for name in sorted(current_names & indexed_names):
            saved_hash = self.file_snapshot[name].get("file_hash")
            now_hash = file_sha256(current_map[name])
            if now_hash != saved_hash:
                modified.append(name)

        is_stale = bool(added or removed or modified)
        reasons = []
        if added:
            reasons.append(f"added: {', '.join(added)}")
        if removed:
            reasons.append(f"removed: {', '.join(removed)}")
        if modified:
            reasons.append(f"modified: {', '.join(modified)}")

        return {
            "is_stale": is_stale,
            "reason": "; ".join(reasons) if reasons else "Index matches current library files.",
            "modified": modified,
            "added": added,
            "removed": removed,
        }
