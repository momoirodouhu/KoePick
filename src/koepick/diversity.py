"""Embedding diversity analysis and near-duplicate filtering for anchor voices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class NearDuplicatePair:
    """Pair of anchor IDs whose cosine similarity exceeds the threshold."""

    anchor_a: str
    anchor_b: str
    similarity: float


@dataclass(frozen=True)
class DiversityReport:
    """Summary statistics of pairwise cosine similarities across anchor embeddings."""

    count: int
    mean_pairwise_similarity: float
    max_pairwise_similarity: float
    min_pairwise_similarity: float
    median_nearest_neighbor_similarity: float
    near_duplicate_pairs: list[NearDuplicatePair]


def normalize_embedding(emb: torch.Tensor) -> np.ndarray:
    """Flatten a speaker embedding tensor to a 1D L2-normalized float32 vector."""
    vec = emb.detach().cpu().float().reshape(-1).numpy()
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def stack_normalized_embeddings(embeddings: list[torch.Tensor]) -> np.ndarray:
    """Stack speaker embeddings into an `(N, D)` L2-normalized float32 matrix."""
    if not embeddings:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([normalize_embedding(e) for e in embeddings], axis=0)


def max_cosine_similarity(
    candidate: torch.Tensor,
    existing_unit_matrix: np.ndarray,
) -> tuple[float, int | None]:
    """Return `(max_similarity, best_index)` of `candidate` against `existing_unit_matrix`."""
    if existing_unit_matrix.size == 0:
        return 0.0, None
    cand_unit = normalize_embedding(candidate)
    sims = existing_unit_matrix @ cand_unit
    best_idx = int(np.argmax(sims))
    return float(sims[best_idx]), best_idx


def analyze_embedding_diversity(
    embeddings: list[torch.Tensor],
    ids: list[str] | None = None,
    *,
    similarity_threshold: float = 0.92,
) -> DiversityReport:
    """Compute pairwise cosine similarity statistics and detect near-duplicates."""
    n = len(embeddings)
    if ids is None:
        ids = [str(i) for i in range(n)]
    if len(ids) != n:
        raise ValueError("embeddings and ids length mismatch.")

    if n < 2:
        return DiversityReport(
            count=n,
            mean_pairwise_similarity=0.0,
            max_pairwise_similarity=0.0,
            min_pairwise_similarity=0.0,
            median_nearest_neighbor_similarity=0.0,
            near_duplicate_pairs=[],
        )

    unit_mat = stack_normalized_embeddings(embeddings)
    sim_mat = unit_mat @ unit_mat.T
    tri_i, tri_j = np.triu_indices(n, k=1)
    pair_sims = sim_mat[tri_i, tri_j]

    # Nearest-neighbor similarity per item (excluding self)
    sim_no_self = sim_mat.copy()
    np.fill_diagonal(sim_no_self, -np.inf)
    nn_sims = np.max(sim_no_self, axis=1)

    duplicates: list[NearDuplicatePair] = []
    for idx_a, idx_b, sim_val in zip(tri_i, tri_j, pair_sims, strict=True):
        if float(sim_val) >= similarity_threshold:
            duplicates.append(
                NearDuplicatePair(
                    anchor_a=ids[int(idx_a)],
                    anchor_b=ids[int(idx_b)],
                    similarity=float(sim_val),
                )
            )
    duplicates.sort(key=lambda p: p.similarity, reverse=True)

    return DiversityReport(
        count=n,
        mean_pairwise_similarity=float(np.mean(pair_sims)),
        max_pairwise_similarity=float(np.max(pair_sims)),
        min_pairwise_similarity=float(np.min(pair_sims)),
        median_nearest_neighbor_similarity=float(np.median(nn_sims)),
        near_duplicate_pairs=duplicates,
    )


def filter_diverse_embeddings(
    embeddings: list[torch.Tensor],
    ids: list[str],
    *,
    max_similarity: float = 0.92,
) -> tuple[list[int], list[tuple[int, str, float]]]:
    """Greedily keep embeddings whose cosine similarity to kept ones is `< max_similarity`.

    Returns:
        `(kept_indices, dropped)` where `dropped` is a list of
        `(dropped_index, closest_kept_id, similarity)`.
    """
    if len(embeddings) != len(ids):
        raise ValueError("embeddings and ids length mismatch.")

    kept_indices: list[int] = []
    kept_vecs: list[np.ndarray] = []
    dropped: list[tuple[int, str, float]] = []

    for idx, emb in enumerate(embeddings):
        vec = normalize_embedding(emb)
        if not kept_vecs:
            kept_indices.append(idx)
            kept_vecs.append(vec)
            continue

        mat = np.stack(kept_vecs, axis=0)
        sims = mat @ vec
        best_pos = int(np.argmax(sims))
        best_sim = float(sims[best_pos])
        if best_sim >= max_similarity:
            closest_id = ids[kept_indices[best_pos]]
            dropped.append((idx, closest_id, best_sim))
        else:
            kept_indices.append(idx)
            kept_vecs.append(vec)

    return kept_indices, dropped
