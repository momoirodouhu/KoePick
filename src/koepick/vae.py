"""Lightweight MLP-VAE for compressing (16, 768) speaker embeddings to a low-dim latent space."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class SpeakerVAEConfig:
    """Architecture configuration for `SpeakerVAE`."""

    num_tokens: int = 16
    token_dim: int = 768
    latent_dim: int = 10
    hidden_dim: int = 512
    dropout: float = 0.1

    @property
    def flat_dim(self) -> int:
        return self.num_tokens * self.token_dim


class SpeakerVAE(nn.Module):
    """Variational Autoencoder over standardized flattened `(S, D)` speaker embeddings."""

    def __init__(self, config: SpeakerVAEConfig) -> None:
        super().__init__()
        self.config = config
        flat_dim = config.flat_dim
        h = config.hidden_dim

        self.encoder = nn.Sequential(
            nn.Linear(flat_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h, h // 2),
            nn.LayerNorm(h // 2),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(h // 2, config.latent_dim)
        self.fc_logvar = nn.Linear(h // 2, config.latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(config.latent_dim, h // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h // 2, h),
            nn.GELU(),
            nn.Linear(h, flat_dim),
        )
        # Linear skip connection allows smooth outward extrapolation without LayerNorm clamping
        self.decoder_skip = nn.Linear(config.latent_dim, flat_dim)

        # Standardization buffers (registered so they save/load with state_dict)
        self.register_buffer("feat_mean", torch.zeros(flat_dim))
        self.register_buffer("feat_std", torch.ones(flat_dim))

    def set_normalization(self, x_flat: torch.Tensor) -> None:
        """Fit per-dimension mean and std from training embeddings `(N, flat_dim)`."""
        mean = x_flat.mean(dim=0)
        std = x_flat.std(dim=0).clamp(min=1e-4)
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(x.shape[0], -1)
        return (flat - self.feat_mean) / self.feat_std

    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        flat = x_norm * self.feat_std + self.feat_mean
        return flat.reshape(x_norm.shape[0], self.config.num_tokens, self.config.token_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, S, D)` or `(B, S*D)` embeddings into `(mu, logvar)`."""
        x_norm = self.normalize(x)
        h = self.encoder(x_norm)
        return self.fc_mu(h), self.fc_logvar(h).clamp(min=-10.0, max=6.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent `(B, latent_dim)` back to `(B, S, D)` speaker embeddings."""
        recon_norm = self.decoder(z) + self.decoder_skip(z)
        return self.denormalize(recon_norm)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(recon_emb, recon_norm, mu, logvar)`."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu
        recon_norm = self.decoder(z) + self.decoder_skip(z)
        recon_emb = self.denormalize(recon_norm)
        return recon_emb, recon_norm, mu, logvar


def compute_vae_loss(
    x: torch.Tensor,
    recon_emb: torch.Tensor,
    recon_norm: torch.Tensor,
    x_norm: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    kl_weight: float = 2e-3,
    cos_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute standardized MSE + cosine direction loss + KL divergence."""
    mse_loss = F.mse_loss(recon_norm, x_norm)

    # Pooled & flat cosine similarity preservation in original embedding space
    x_flat = x.reshape(x.shape[0], -1)
    r_flat = recon_emb.reshape(recon_emb.shape[0], -1)
    cos_flat = 1.0 - F.cosine_similarity(r_flat, x_flat, dim=-1).mean()

    x_pool = x.mean(dim=1)
    r_pool = recon_emb.mean(dim=1)
    cos_pool = 1.0 - F.cosine_similarity(r_pool, x_pool, dim=-1).mean()
    cos_loss = 0.5 * (cos_flat + cos_pool)

    # Mean KL per latent dimension
    kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
    kl_loss = kl_per_dim.mean()

    total = mse_loss + cos_weight * cos_loss + kl_weight * kl_loss
    stats = {
        "loss": float(total.item()),
        "mse": float(mse_loss.item()),
        "cos_loss": float(cos_loss.item()),
        "kl": float(kl_loss.item()),
    }
    return total, stats


def save_vae_checkpoint(model: SpeakerVAE, path: str | Path, *, metrics: dict | None = None) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "metrics": metrics or {},
    }
    torch.save(payload, str(out_path))
    return out_path


def load_vae_checkpoint(path: str | Path, *, device: str = "cpu") -> tuple[SpeakerVAE, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=True)
    cfg = SpeakerVAEConfig(**payload["config"])
    model = SpeakerVAE(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("metrics", {})
