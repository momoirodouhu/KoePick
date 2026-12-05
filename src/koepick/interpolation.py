"""SLERP and geometric interpolation utilities for speaker embeddings."""

from __future__ import annotations

import torch


def slerp_embeddings(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    t: float,
    *,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Spherical linear interpolation between two speaker embeddings.

    Supports both 2D `(S, D)` token-sequence embeddings (interpolated per token
    or globally; here per-token preserves per-token norm structure) and 1D `(D,)`
    vectors.

    Args:
        emb_a: First speaker embedding tensor.
        emb_b: Second speaker embedding tensor with matching shape.
        t: Interpolation weight in `[0.0, 1.0]` (`0.0` -> `emb_a`, `1.0` -> `emb_b`).
        eps: Threshold below which norms or angles fall back to linear interpolation.

    Returns:
        Interpolated tensor with the same shape and dtype as `emb_a`.
    """
    if emb_a.shape != emb_b.shape:
        raise ValueError(
            f"Shape mismatch for SLERP: emb_a={tuple(emb_a.shape)}, emb_b={tuple(emb_b.shape)}"
        )
    if emb_a.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D embedding tensor, got ndim={emb_a.ndim}")

    orig_dtype = emb_a.dtype
    a = emb_a.float()
    b = emb_b.float()

    t_clamped = float(t)
    if t_clamped <= 0.0:
        return a.to(orig_dtype)
    if t_clamped >= 1.0:
        return b.to(orig_dtype)

    norm_a = a.norm(dim=-1, keepdim=True)
    norm_b = b.norm(dim=-1, keepdim=True)

    # Guard against near-zero vectors
    valid_norm = (norm_a > eps) & (norm_b > eps)
    a_unit = torch.where(valid_norm, a / norm_a.clamp_min(eps), a)
    b_unit = torch.where(valid_norm, b / norm_b.clamp_min(eps), b)

    dot = (a_unit * b_unit).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    # Fall back to LERP where angle is very small or norm is zero
    use_slerp = valid_norm & (sin_omega.abs() > 1e-4)

    w_a = torch.sin((1.0 - t_clamped) * omega) / sin_omega.clamp_min(eps)
    w_b = torch.sin(t_clamped * omega) / sin_omega.clamp_min(eps)
    slerp_dir = w_a * a_unit + w_b * b_unit

    lerp_dir = (1.0 - t_clamped) * a_unit + t_clamped * b_unit
    interp_dir = torch.where(use_slerp, slerp_dir, lerp_dir)

    # Interpolate magnitude linearly
    interp_norm = (1.0 - t_clamped) * norm_a + t_clamped * norm_b
    out = torch.where(valid_norm, interp_dir * interp_norm, (1.0 - t_clamped) * a + t_clamped * b)
    return out.to(orig_dtype)


def check_embedding_health(emb: torch.Tensor) -> dict[str, float | bool]:
    """Return basic numerical health diagnostics for a speaker embedding tensor."""
    f = emb.float()
    has_nan = bool(torch.isnan(f).any().item())
    has_inf = bool(torch.isinf(f).any().item())
    norm_mean = float(f.norm(dim=-1).mean().item()) if f.ndim >= 1 else float(f.norm().item())
    return {
        "has_nan": has_nan,
        "has_inf": has_inf,
        "norm_mean": norm_mean,
        "std": float(f.std().item()),
    }
