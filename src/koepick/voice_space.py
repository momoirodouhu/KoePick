"""VAE continuous latent voice space backed by region distribution profiles."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from koepick.vae import SpeakerVAE, load_vae_checkpoint


def build_vae_profile_payload(
    items: list[dict],
    embeddings: list[torch.Tensor],
    vae: SpeakerVAE,
) -> dict:
    """Encode speaker embeddings with `vae` and aggregate per-attribute latent distributions."""
    if len(items) != len(embeddings):
        raise ValueError("items and embeddings length mismatch.")
    if not items:
        raise ValueError("At least 1 embedding is required to build a VAE profile.")

    with torch.inference_mode():
        mu, _ = vae.encode(torch.stack([e.detach().cpu().float() for e in embeddings], dim=0))
        raw_z = mu.numpy()

    z_scale = float(np.std(raw_z)) or 1.0
    coords = raw_z / z_scale
    max_coord_norm = float(np.max(np.linalg.norm(coords, axis=1)))
    global_std = np.std(raw_z, axis=0)

    genders = sorted({str(item["gender"]) for item in items}) + ["any"]
    ages = sorted({str(item["age"]) for item in items}) + ["any"]
    styles = sorted({str(item["style"]) for item in items}) + ["any"]

    profiles: dict[str, dict] = {}
    for g in genders:
        for a in ages:
            for s in styles:
                idxs = [
                    idx
                    for idx, item in enumerate(items)
                    if (g == "any" or item["gender"] == g)
                    and (a == "any" or item["age"] == a)
                    and (s == "any" or item["style"] == s)
                ]
                if not idxs:
                    continue
                pts = raw_z[idxs]
                mean = np.mean(pts, axis=0)
                std = (
                    global_std * 0.6
                    if len(idxs) == 1
                    else np.maximum(np.std(pts, axis=0), global_std * 0.35)
                )
                profiles[f"{g}|{a}|{s}"] = {
                    "count": len(idxs),
                    "mean": [round(float(v), 6) for v in mean],
                    "std": [round(float(v), 6) for v in std],
                }

    return {
        "format": "koepick_vae_profile_v1",
        "latent_dim": int(vae.config.latent_dim),
        "z_scale": z_scale,
        "max_coord_norm": max_coord_norm,
        "embed_shape": [int(vae.config.num_tokens), int(vae.config.token_dim)],
        "profiles": profiles,
    }


class VoiceSpace:
    """Manages continuous SpeakerVAE latent exploration using region distribution profiles."""

    def __init__(
        self,
        vae_ckpt: str | Path,
        region_profiles: dict[str, dict],
        *,
        z_scale: float | None = None,
        max_coord_norm: float | None = None,
    ) -> None:
        if not region_profiles:
            raise ValueError("VoiceSpace requires at least 1 region profile.")

        vae, _ = load_vae_checkpoint(vae_ckpt, device="cpu")
        self.vae: SpeakerVAE = vae
        self.latent_dim: int = vae.config.latent_dim
        self.embed_shape: tuple[int, int] = (vae.config.num_tokens, vae.config.token_dim)
        self.region_profiles: dict[str, dict] = region_profiles

        region_items = [
            (key, stats)
            for key, stats in region_profiles.items()
            if "any" not in key.split("|")
        ]
        if not region_items:
            region_items = list(region_profiles.items())

        self.region_labels: list[str] = []
        raw_z_list: list[list[float]] = []
        for key, stats in region_items:
            parts = key.split("|")
            label = " / ".join(parts) if len(parts) == 3 else key
            self.region_labels.append(label)
            raw_z_list.append(stats["mean"])

        raw_z = np.asarray(raw_z_list, dtype=np.float32)
        if raw_z.ndim != 2 or raw_z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Profile latent dim {raw_z.shape[1] if raw_z.ndim == 2 else raw_z.shape} "
                f"does not match VAE latent_dim {self.latent_dim}."
            )

        self._z_scale: float = float(z_scale) if z_scale is not None else (float(np.std(raw_z)) or 1.0)
        self.coords: np.ndarray = raw_z / self._z_scale
        self._max_coord_norm: float = (
            float(max_coord_norm)
            if max_coord_norm is not None
            else (float(np.max(np.linalg.norm(self.coords, axis=1))) or 1.0)
        )

    @classmethod
    def from_vae_profile(
        cls,
        profile_path: str | Path,
        *,
        vae_ckpt: str | Path,
    ) -> VoiceSpace:
        """Load VoiceSpace from a SpeakerVAE checkpoint and region distribution profile JSON."""
        prof_file = Path(profile_path)
        payload = json.loads(prof_file.read_text(encoding="utf-8"))
        fmt = payload.get("format")
        if fmt != "koepick_vae_profile_v1":
            raise ValueError(
                f"Unsupported profile format {fmt!r} in {prof_file}; expected 'koepick_vae_profile_v1'."
            )
        return cls(
            vae_ckpt=vae_ckpt,
            region_profiles=payload["profiles"],
            z_scale=payload.get("z_scale"),
            max_coord_norm=payload.get("max_coord_norm"),
        )

    def _lookup_region_stats(
        self,
        *,
        gender: str | None = None,
        age: str | None = None,
        style: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        g = gender or "any"
        a = age or "any"
        s = style or "any"
        for key in (f"{g}|{a}|{s}", f"{g}|{a}|any", f"{g}|any|any", "any|any|any"):
            if key in self.region_profiles:
                entry = self.region_profiles[key]
                mean = np.asarray(entry["mean"], dtype=np.float64) / self._z_scale
                std = np.asarray(entry["std"], dtype=np.float64) / self._z_scale
                return mean, std
        first = next(iter(self.region_profiles.values()))
        return (
            np.asarray(first["mean"], dtype=np.float64) / self._z_scale,
            np.asarray(first["std"], dtype=np.float64) / self._z_scale,
        )

    def centroid_coord(
        self,
        *,
        gender: str | None = None,
        age: str | None = None,
        style: str | None = None,
    ) -> np.ndarray:
        """Return the normalized mean coordinate for the specified attributes (or global center)."""
        if gender is None and age is None and style is None and "any|any|any" in self.region_profiles:
            mean, _ = self._lookup_region_stats()
            return mean.copy()
        if gender is not None or age is not None or style is not None:
            mean, _ = self._lookup_region_stats(gender=gender, age=age, style=style)
            return mean.copy()
        return np.mean(self.coords, axis=0).astype(np.float64)

    def clamp_coord(self, z: np.ndarray) -> np.ndarray:
        """Gently clamp latent coordinate `z` within `1.8 * max_coord_norm` for decode stability."""
        max_norm = self._max_coord_norm * 1.8
        norm = float(np.linalg.norm(z))
        if norm > max_norm > 0.0:
            return (z * (max_norm / norm)).astype(z.dtype, copy=False)
        return z.copy()

    def nearest_region_label(self, z: np.ndarray) -> str:
        """Return the human-readable label of the closest attribute region center to `z`."""
        dists = np.linalg.norm(self.coords - z[None, :], axis=1)
        return self.region_labels[int(np.argmin(dists))]

    def sample_region_coords(
        self,
        *,
        gender: str | None = None,
        age: str | None = None,
        style: str | None = None,
        count: int = 3,
        n_pool: int = 18,
        rng: np.random.Generator | None = None,
    ) -> list[np.ndarray]:
        """Sample `count` diverse coordinates within the matching attribute distribution."""
        gen = rng if rng is not None else np.random.default_rng()
        mean, std = self._lookup_region_stats(gender=gender, age=age, style=style)
        pool = [
            self.clamp_coord(mean + gen.normal(0.0, 1.0, size=self.latent_dim) * std)
            for _ in range(max(count, n_pool))
        ]
        # Start from a random point in the pool so repeated runs give fresh voices,
        # then pick remaining points via farthest-point sampling for clear contrast.
        first_idx = int(gen.integers(0, len(pool)))
        selected_indices = [first_idx]
        while len(selected_indices) < min(count, len(pool)):
            best_idx = None
            best_min_dist = -1.0
            for idx, pt in enumerate(pool):
                if idx in selected_indices:
                    continue
                min_d = min(float(np.linalg.norm(pt - pool[s])) for s in selected_indices)
                if min_d > best_min_dist:
                    best_min_dist = min_d
                    best_idx = idx
            if best_idx is None:
                break
            selected_indices.append(best_idx)
        return [pool[i].copy() for i in selected_indices]

    def decode_embedding(self, z: np.ndarray) -> tuple[torch.Tensor, str]:
        """Decode a latent coordinate `z` to `(speaker_embedding, nearest_region_label)`."""
        z_clamped = self.clamp_coord(z)
        z_raw = torch.tensor(z_clamped * self._z_scale, dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode():
            emb = self.vae.decode(z_raw)[0].cpu()
        return emb, self.nearest_region_label(z_clamped)
