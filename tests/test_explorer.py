"""Unit and convergence simulation tests for PairwiseGP and VoiceExplorer."""

import json
from pathlib import Path

import numpy as np
import torch

from koepick.explorer import PairwiseGPModel, VoiceExplorer
from koepick.vae import SpeakerVAE, SpeakerVAEConfig, save_vae_checkpoint
from koepick.voice_space import VoiceSpace, build_vae_profile_payload


def _make_vae_space(tmp_path: Path, n: int = 24, latent_dim: int = 8) -> VoiceSpace:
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

    cfg = SpeakerVAEConfig(num_tokens=16, token_dim=64, latent_dim=latent_dim, hidden_dim=64)
    vae = SpeakerVAE(cfg)
    vae.set_normalization(torch.stack(embeddings, dim=0).reshape(n, -1))
    ckpt_path = save_vae_checkpoint(vae, tmp_path / "test_vae.pt")

    payload = build_vae_profile_payload(items, embeddings, vae)
    profile_path = tmp_path / "vae_profile.json"
    profile_path.write_text(json.dumps(payload), encoding="utf-8")
    return VoiceSpace.from_vae_profile(profile_path, vae_ckpt=ckpt_path)


def test_pairwise_gp_prefers_higher_utility_region() -> None:
    gp = PairwiseGPModel(lengthscale=1.0)
    obs = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    # Point 1 beats point 0 and point 2
    comparisons = [(1, 0), (1, 2)]
    queries = np.array([[2.0, 0.0], [0.0, 0.0], [-2.0, 0.0]])
    mean, std = gp.fit_predict(obs, comparisons, queries)
    assert mean[0] > mean[1]
    assert std[2] > std[0]  # Unexplored region has higher uncertainty


def test_explorer_15_step_simulation_converges_toward_target(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, n=24, latent_dim=6)
    explorer = VoiceExplorer(space, seed=7, global_steps=6, wildcard_interval=5)

    reps = explorer.start_from_onboarding_coords(gender="female", age="young", style="anime")
    assert len(reps) == 3
    explorer.select_initial_coord(reps[0])

    # Hidden target: a specific region center offset from initial coord
    target_z = space.centroid_coord(gender="female", age="young", style="realistic")
    initial_dist = float(np.linalg.norm(explorer.incumbent_z - target_z))

    modes_seen = set()
    for _ in range(15):
        cand_a, cand_b, mode = explorer.next_ab_pair()
        modes_seen.add(mode)
        dist_a = float(np.linalg.norm(cand_a - target_z))
        dist_b = float(np.linalg.norm(cand_b - target_z))
        feedback = "prefer_a" if dist_a <= dist_b else "prefer_b"
        explorer.record_feedback(cand_a, cand_b, feedback)

    final_dist = float(np.linalg.norm(explorer.incumbent_z - target_z))
    assert "global" in modes_seen
    assert "wildcard" in modes_seen
    assert "local" in modes_seen
    assert final_dist <= initial_dist


def test_explorer_near_and_expand_actions(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, n=18, latent_dim=6)
    explorer = VoiceExplorer(space, seed=99)
    cand_a, cand_b, _ = explorer.next_ab_pair()
    explorer.record_feedback(cand_a, cand_b, "near_b")
    assert explorer.step == 1
    assert len(explorer.negative_z) == 1

    prev_boost = explorer.spread_boost
    explorer.expand_search()
    assert explorer.spread_boost > prev_boost

    # Decode final incumbent to a valid speaker embedding
    emb, region = space.decode_embedding(explorer.incumbent_z)
    assert emb.shape == (16, 64)
    assert region in space.region_labels


def test_vae_mode_proposes_novel_a_and_converges(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, n=24, latent_dim=8)
    explorer = VoiceExplorer(space, seed=11, global_steps=6, wildcard_interval=5)
    reps = explorer.start_from_onboarding_coords()
    explorer.select_initial_coord(reps[0])

    target_z = space.centroid_coord(gender="female") * 1.15
    initial_dist = float(np.linalg.norm(explorer.incumbent_z - target_z))

    a_shifts: list[float] = []
    for step in range(12):
        prev_inc = explorer.incumbent_z.copy()
        cand_a, cand_b, _ = explorer.next_ab_pair()
        if step > 0:
            a_shifts.append(float(np.linalg.norm(cand_a - prev_inc)))
        dist_a = float(np.linalg.norm(cand_a - target_z))
        dist_b = float(np.linalg.norm(cand_b - target_z))
        explorer.record_feedback(cand_a, cand_b, "prefer_a" if dist_a <= dist_b else "prefer_b")

    final_dist = float(np.linalg.norm(explorer.incumbent_z - target_z))
    assert a_shifts[0] >= 0.30  # Early steps move appreciably
    assert min(a_shifts) >= 0.10  # A never freezes on the previous incumbent
    assert explorer.momentum_dir is not None or final_dist < initial_dist
    assert final_dist < initial_dist


def test_adaptive_search_radius_expands_on_neither(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, n=18, latent_dim=6)
    explorer = VoiceExplorer(space, seed=5)
    r0 = explorer.search_radius

    a1, b1, _ = explorer.next_ab_pair()
    explorer.record_feedback(a1, b1, "neither")
    r_after_neither = explorer.search_radius
    assert r0 <= r_after_neither <= r0 * 1.1
