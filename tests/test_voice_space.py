"""Unit tests for VAE profile VoiceSpace."""

import json
from pathlib import Path

import numpy as np
import torch

from koepick.vae import SpeakerVAE, SpeakerVAEConfig, save_vae_checkpoint
from koepick.voice_space import VoiceSpace, build_vae_profile_payload


def _make_vae_profile_space(tmp_path: Path, n: int = 18) -> VoiceSpace:
    rng = np.random.default_rng(123)
    torch.manual_seed(42)
    genders = ("female", "male", "neutral")
    ages = ("young", "adult", "mature")
    styles = ("anime", "balanced", "realistic")

    items: list[dict] = []
    embeddings: list[torch.Tensor] = []
    for i in range(n):
        g = genders[i % len(genders)]
        a = ages[(i // len(genders)) % len(ages)]
        s = styles[(i // (len(genders) * len(ages))) % len(styles)]
        items.append({"gender": g, "age": a, "style": s})
        base = torch.from_numpy(rng.normal(0.0, 0.2, size=(16, 64)).astype(np.float32))
        if g == "female":
            base[:, :16] += 1.0
        elif g == "male":
            base[:, :16] -= 1.0
        if a == "young":
            base[:, 16:32] += 0.8
        elif a == "mature":
            base[:, 16:32] -= 0.8
        embeddings.append(base)

    cfg = SpeakerVAEConfig(num_tokens=16, token_dim=64, latent_dim=6, hidden_dim=64)
    vae = SpeakerVAE(cfg)
    vae.set_normalization(torch.stack(embeddings, dim=0).reshape(n, -1))
    ckpt = save_vae_checkpoint(vae, tmp_path / "space_vae.pt")

    payload = build_vae_profile_payload(items, embeddings, vae)
    profile_path = tmp_path / "vae_profile.json"
    profile_path.write_text(json.dumps(payload), encoding="utf-8")
    return VoiceSpace.from_vae_profile(profile_path, vae_ckpt=ckpt)


def test_voice_space_profile_load_and_decode(tmp_path: Path) -> None:
    space = _make_vae_profile_space(tmp_path, 18)
    assert space.latent_dim == 6
    assert space.embed_shape == (16, 64)
    assert len(space.region_labels) >= 2

    z = np.ones(space.latent_dim, dtype=np.float64) * 0.5
    emb, region = space.decode_embedding(z)
    assert emb.shape == (16, 64)
    assert not torch.isnan(emb).any()
    assert region in space.region_labels


def test_voice_space_region_sampling_and_clamp(tmp_path: Path) -> None:
    space = _make_vae_profile_space(tmp_path, 18)
    coords = space.sample_region_coords(
        gender="female", age="young", style="anime", count=3, rng=np.random.default_rng(1)
    )
    assert len(coords) == 3
    assert all(c.shape == (6,) for c in coords)

    huge = np.ones(space.latent_dim, dtype=np.float64) * 100.0
    clamped = space.clamp_coord(huge)
    assert np.linalg.norm(clamped) < np.linalg.norm(huge)
