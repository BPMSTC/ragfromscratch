"""Pure-Python vector math from scratch (Steps 3 & 5).

No numpy, no scikit-learn, no hidden linear algebra calls — every operation is a
readable Python loop so students can see *exactly* how semantic similarity and
2D "meaning map" projection work.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def dot_product(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Multiply matching coordinates and sum them: sum(a_i * b_i)."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} vs {len(vec_b)}")
    total = 0.0
    for a, b in zip(vec_a, vec_b):
        total += a * b
    return total


def magnitude(vec: Sequence[float]) -> float:
    """Compute Euclidean (L2) length of a vector: sqrt(sum(v_i^2))."""
    return math.sqrt(sum(v * v for v in vec))


def normalize(vec: Sequence[float]) -> List[float]:
    """Scale a vector so its length equals 1.0."""
    mag = magnitude(vec)
    if mag == 0.0:
        return [0.0 for _ in vec]
    return [v / mag for v in vec]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Measure the angle between two meaning vectors.

    Returns a number between -1.0 (opposite) and +1.0 (identical direction).
    Formula: (A · B) / (||A|| * ||B||)
    """
    mag_a = magnitude(vec_a)
    mag_b = magnitude(vec_b)
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot_product(vec_a, vec_b) / (mag_a * mag_b)


def euclidean_distance(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Straight-line distance between two coordinate points in embedding space."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} vs {len(vec_b)}")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec_a, vec_b)))


def _mat_vec_cov(centered: List[List[float]], vec: List[float]) -> List[float]:
    """Multiply the sample covariance matrix (X^T X) by a vector without building X^T X."""
    n_samples = len(centered)
    dim = len(vec)
    # Step 1: projections = X * vec  (length = n_samples)
    proj = [sum(row[j] * vec[j] for j in range(dim)) for row in centered]
    # Step 2: result = X^T * proj    (length = dim)
    result = [0.0] * dim
    for i in range(n_samples):
        p = proj[i]
        row = centered[i]
        for j in range(dim):
            result[j] += row[j] * p
    return result


def _power_iteration(centered: List[List[float]], dim: int, seed_vec: List[float], steps: int = 24) -> List[float]:
    """Find the dominant principal component direction using power iteration."""
    v = normalize(seed_vec)
    for _ in range(steps):
        nxt = _mat_vec_cov(centered, v)
        nrm = magnitude(nxt)
        if nrm < 1e-12:
            return v
        v = [x / nrm for x in nxt]
    return v


def fit_pca_2d(vectors: Sequence[Sequence[float]]) -> dict:
    """Fit a lightweight 2D PCA projection entirely in pure Python.

    Stores the mean vector and top 2 principal axes so new user questions can
    be projected onto the exact same 2D Meaning Map at query time!
    """
    n = len(vectors)
    if n == 0:
        return {"mean": [], "pc1": [], "pc2": []}
    dim = len(vectors[0])

    # Compute column-wise mean
    mean = [sum(v[j] for v in vectors) / n for j in range(dim)]
    centered = [[v[j] - mean[j] for j in range(dim)] for v in vectors]

    if n == 1:
        return {"mean": mean, "pc1": [1.0] + [0.0] * (dim - 1), "pc2": [0.0, 1.0] + [0.0] * max(0, dim - 2)}

    # Deterministic seed vectors avoid random jitter across runs
    seed1 = [math.sin((j + 1) * 1.13) for j in range(dim)]
    pc1 = _power_iteration(centered, dim, seed1)

    # Deflate along pc1 to find the orthogonal second principal axis
    deflated: List[List[float]] = []
    for row in centered:
        coeff = dot_product(row, pc1)
        deflated.append([row[j] - coeff * pc1[j] for j in range(dim)])

    seed2 = [math.cos((j + 1) * 2.07) for j in range(dim)]
    # Orthogonalize seed2 against pc1
    c2 = dot_product(seed2, pc1)
    seed2 = [seed2[j] - c2 * pc1[j] for j in range(dim)]
    pc2 = _power_iteration(deflated, dim, seed2)

    return {"mean": mean, "pc1": pc1, "pc2": pc2}


def apply_pca_2d(vector: Sequence[float], pca_model: dict) -> Tuple[float, float]:
    """Project a single high-dimensional embedding into (x, y) coordinates."""
    mean = pca_model.get("mean") or []
    pc1 = pca_model.get("pc1") or []
    pc2 = pca_model.get("pc2") or []
    if not mean or len(vector) != len(mean):
        return (0.0, 0.0)
    centered = [vector[j] - mean[j] for j in range(len(mean))]
    return (round(dot_product(centered, pc1), 5), round(dot_product(centered, pc2), 5))


def project_to_2d(vectors: Sequence[Sequence[float]]) -> Tuple[List[Tuple[float, float]], dict]:
    """Fit PCA and return both normalized (x, y) points and the reusable projection model."""
    model = fit_pca_2d(vectors)
    coords = [apply_pca_2d(v, model) for v in vectors]
    return coords, model
