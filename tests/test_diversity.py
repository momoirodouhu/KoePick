"""Unit tests for embedding diversity analysis and filtering."""

import torch

from koepick.diversity import (
    analyze_embedding_diversity,
    filter_diverse_embeddings,
    max_cosine_similarity,
    stack_normalized_embeddings,
)


def test_analyze_and_filter_diverse_embeddings() -> None:
    e0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    e1 = torch.tensor([[0.999, 0.04, 0.0, 0.0]])  # very close to e0
    e2 = torch.tensor([[0.0, 1.0, 0.0, 0.0]])     # orthogonal
    e3 = torch.tensor([[0.0, 0.0, 1.0, 0.0]])     # orthogonal

    ids = ["a", "b_dup", "c", "d"]
    embs = [e0, e1, e2, e3]

    report = analyze_embedding_diversity(embs, ids, similarity_threshold=0.95)
    assert report.count == 4
    assert len(report.near_duplicate_pairs) == 1
    assert report.near_duplicate_pairs[0].anchor_a == "a"
    assert report.near_duplicate_pairs[0].anchor_b == "b_dup"
    assert report.near_duplicate_pairs[0].similarity > 0.99

    kept, dropped = filter_diverse_embeddings(embs, ids, max_similarity=0.95)
    assert kept == [0, 2, 3]
    assert len(dropped) == 1
    assert dropped[0][0] == 1
    assert dropped[0][1] == "a"


def test_max_cosine_similarity_empty_and_nonempty() -> None:
    cand = torch.tensor([[1.0, 0.0]])
    empty = stack_normalized_embeddings([])
    sim, idx = max_cosine_similarity(cand, empty)
    assert sim == 0.0
    assert idx is None

    mat = stack_normalized_embeddings([torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0, 0.0]])])
    sim, idx = max_cosine_similarity(cand, mat)
    assert idx == 1
    assert sim > 0.999
