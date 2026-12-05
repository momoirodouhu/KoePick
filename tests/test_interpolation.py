"""Unit tests for SLERP interpolation and health checks."""

import pytest
import torch

from koepick.interpolation import check_embedding_health, slerp_embeddings


def test_slerp_endpoints_and_midpoint() -> None:
    a = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    b = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])

    out_0 = slerp_embeddings(a, b, 0.0)
    out_1 = slerp_embeddings(a, b, 1.0)
    assert torch.allclose(out_0, a)
    assert torch.allclose(out_1, b)

    mid = slerp_embeddings(a, b, 0.5)
    assert mid.shape == a.shape
    # Norms should be preserved (1.0 for row 0, 2.0 for row 1)
    assert torch.allclose(mid.norm(dim=-1), torch.tensor([1.0, 2.0]), atol=1e-5)
    # Direction at midpoint of orthogonal vectors should be equal along both axes
    assert torch.allclose(mid[0, 0], mid[0, 1], atol=1e-5)


def test_slerp_identical_vectors_fallback() -> None:
    a = torch.randn(16, 768)
    mid = slerp_embeddings(a, a.clone(), 0.5)
    assert torch.allclose(mid, a, atol=1e-5)
    health = check_embedding_health(mid)
    assert not health["has_nan"]
    assert not health["has_inf"]


def test_slerp_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        slerp_embeddings(torch.zeros(16, 768), torch.zeros(24, 768), 0.5)
