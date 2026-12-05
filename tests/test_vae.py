"""Unit tests for SpeakerVAE."""

import json
from pathlib import Path

import numpy as np
import torch

from koepick.vae import (
    SpeakerVAE,
    SpeakerVAEConfig,
    compute_vae_loss,
    load_vae_checkpoint,
    save_vae_checkpoint,
)
from koepick.voice_space import VoiceSpace, build_vae_profile_payload


def test_speaker_vae_forward_loss_and_roundtrip(tmp_path: Path) -> None:
    cfg = SpeakerVAEConfig(num_tokens=16, token_dim=32, latent_dim=6, hidden_dim=64)
    model = SpeakerVAE(cfg)
    x = torch.randn(8, 16, 32)
    model.set_normalization(x.reshape(8, -1))

    model.train()
    x_norm = model.normalize(x)
    recon_emb, recon_norm, mu, logvar = model(x)
    assert recon_emb.shape == (8, 16, 32)
    assert recon_norm.shape == (8, 16 * 32)
    assert mu.shape == (8, 6)
    assert logvar.shape == (8, 6)

    loss, stats = compute_vae_loss(x, recon_emb, recon_norm, x_norm, mu, logvar)
    assert loss.item() > 0.0
    assert "mse" in stats and "cos_loss" in stats and "kl" in stats

    ckpt = tmp_path / "vae.pt"
    save_vae_checkpoint(model, ckpt, metrics={"val_cos": 0.9})
    loaded, metrics = load_vae_checkpoint(ckpt)
    assert metrics == {"val_cos": 0.9}

    model.eval()
    loaded.eval()
    with torch.inference_mode():
        z = torch.randn(2, 6)
        assert torch.allclose(model.decode(z), loaded.decode(z), atol=1e-6)


def test_voice_space_vae_profile_random_sampling_and_session(tmp_path: Path) -> None:
    from koepick.app import KoePickSession
    from koepick.explorer import VoiceExplorer
    from koepick.prefetch import MockSynthesizer, PrefetchAudioQueue

    torch.manual_seed(11)
    cfg = SpeakerVAEConfig(num_tokens=4, token_dim=8, latent_dim=4, hidden_dim=16)
    model = SpeakerVAE(cfg)
    embs = [torch.randn(4, 8) for _ in range(12)]
    model.set_normalization(torch.stack(embs).reshape(12, -1))
    ckpt = save_vae_checkpoint(model, tmp_path / "profile_vae.pt")

    items = [
        {
            "gender": "female" if i % 2 == 0 else "male",
            "age": "young" if i % 3 == 0 else "adult",
            "style": "anime" if i < 6 else "realistic",
        }
        for i in range(12)
    ]
    payload = build_vae_profile_payload(items, embs, model)
    profile_path = tmp_path / "vae_profile.json"
    profile_path.write_text(json.dumps(payload), encoding="utf-8")

    prof_space = VoiceSpace.from_vae_profile(profile_path, vae_ckpt=ckpt)
    assert prof_space.latent_dim == 4
    assert prof_space.embed_shape == (4, 8)

    # Repeated calls sample different starting coordinates within the condition range
    s1 = prof_space.sample_region_coords(
        gender="female", age="young", style="anime", count=3, rng=np.random.default_rng(1)
    )
    s2 = prof_space.sample_region_coords(
        gender="female", age="young", style="anime", count=3, rng=np.random.default_rng(2)
    )
    assert len(s1) == 3 and len(s2) == 3
    assert not np.allclose(s1[0], s2[0])

    # Full explorer + session flow works in profile mode
    explorer = VoiceExplorer(prof_space, seed=21)
    coords = explorer.start_from_onboarding_coords(gender="female", age="young", style="anime")
    assert len(coords) == 3
    explorer.select_initial_coord(coords[0])
    for _ in range(4):
        a_z, b_z, _ = explorer.next_ab_pair()
        explorer.record_feedback(a_z, b_z, "prefer_b")

    queue = PrefetchAudioQueue(prof_space, MockSynthesizer(), cache_dir=tmp_path / "cache")
    try:
        session = KoePickSession(
            prof_space,
            queue,
            export_dir=tmp_path / "exports",
            state_path=tmp_path / "state.json",
        )
        rep_coords = session.run_onboarding("female", "young", "anime")
        assert len(rep_coords) == 3
        wav_a, wav_b, status = session.pick_initial_and_start(0)
        assert Path(wav_a).is_file() and Path(wav_b).is_file()
        assert "Step 0" in status
        assert "VAE連続潜在空間" in session.history[0].detail

        # Reload session state and confirm onboarding_filter persists
        restored = KoePickSession(
            prof_space,
            queue,
            export_dir=tmp_path / "exports",
            state_path=tmp_path / "state.json",
        )
        assert restored.explorer.onboarding_filter == ("female", "young", "anime")
    finally:
        queue.shutdown()
