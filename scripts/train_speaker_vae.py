"""Train SpeakerVAE on merged speaker embeddings and evaluate reconstruction + audio quality."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from koepick.audio_qc import WhisperCERChecker, check_audio_signal
from koepick.catalog import DEFAULT_TEST_TEXT
from koepick.tts_engine import (
    DEFAULT_HF_CHECKPOINT,
    EngineConfig,
    KoePickEngine,
    load_speaker_embedding,
    save_speaker_embedding,
)
from koepick.vae import (
    SpeakerVAE,
    SpeakerVAEConfig,
    compute_vae_loss,
    save_vae_checkpoint,
)


def _load_dataset(meta_path: Path) -> tuple[torch.Tensor, list[dict]]:
    items = json.loads(meta_path.read_text(encoding="utf-8"))
    embs = [load_speaker_embedding(item["embed_path"]).float() for item in items]
    return torch.stack(embs, dim=0), items


def _stratified_split(
    items: list[dict], *, val_ratio: float = 0.1, seed: int = 42
) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    edge_idx = [i for i, x in enumerate(items) if x.get("source_dataset") == "anchors_edge"]
    base_idx = [i for i, x in enumerate(items) if x.get("source_dataset") != "anchors_edge"]
    rng.shuffle(edge_idx)
    rng.shuffle(base_idx)

    n_val_edge = max(1, round(len(edge_idx) * val_ratio)) if edge_idx else 0
    n_val_base = max(1, round(len(base_idx) * val_ratio)) if base_idx else 0

    val_idx = edge_idx[:n_val_edge] + base_idx[:n_val_base]
    train_idx = edge_idx[n_val_edge:] + base_idx[n_val_base:]
    return train_idx, val_idx


def _eval_split(
    model: SpeakerVAE,
    x: torch.Tensor,
    items: list[dict],
    indices: list[int],
    device: str,
) -> dict[str, float]:
    model.eval()
    with torch.inference_mode():
        xb = x[indices].to(device)
        recon, _, mu, _ = model(xb)
        cos_flat = F.cosine_similarity(
            recon.reshape(xb.shape[0], -1), xb.reshape(xb.shape[0], -1), dim=-1
        ).cpu().numpy()
        cos_pool = F.cosine_similarity(
            recon.mean(dim=1), xb.mean(dim=1), dim=-1
        ).cpu().numpy()
        mu_np = mu.cpu().numpy()

    is_edge = np.array([items[i].get("source_dataset") == "anchors_edge" for i in indices])
    res = {
        "cos_flat_mean": float(np.mean(cos_flat)),
        "cos_pool_mean": float(np.mean(cos_pool)),
        "cos_pool_min": float(np.min(cos_pool)),
        "mu_std_mean": float(np.mean(np.std(mu_np, axis=0))),
    }
    if np.any(is_edge):
        res["edge_cos_pool_mean"] = float(np.mean(cos_pool[is_edge]))
        res["edge_cos_flat_mean"] = float(np.mean(cos_flat[is_edge]))
    return res


def _run_audio_eval(
    model: SpeakerVAE,
    x: torch.Tensor,
    items: list[dict],
    val_idx: list[int],
    *,
    out_dir: Path,
    device: str,
    seed: int,
) -> None:
    """Synthesize a few reconstructed / interpolated / random-z samples to verify audio."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    # Pick 1 baseline val item and 1 edge val item
    val_base = [i for i in val_idx if items[i].get("source_dataset") != "anchors_edge"]
    val_edge = [i for i in val_idx if items[i].get("source_dataset") == "anchors_edge"]
    idx_base = val_base[0] if val_base else val_idx[0]
    idx_edge = val_edge[0] if val_edge else val_idx[-1]

    with torch.inference_mode():
        mu_pair, _ = model.encode(x[[idx_base, idx_edge]].to(device))
        z_base = mu_pair[0:1]
        z_edge = mu_pair[1:2]
        z_mid = 0.5 * (z_base + z_edge)
        torch.manual_seed(seed)
        z_rand = torch.randn((1, model.config.latent_dim), device=device)

        cases = [
            ("orig_base", x[idx_base].cpu()),
            ("recon_base", model.decode(z_base)[0].cpu()),
            ("orig_edge", x[idx_edge].cpu()),
            ("recon_edge", model.decode(z_edge)[0].cpu()),
            ("vae_midpoint", model.decode(z_mid)[0].cpu()),
            ("vae_random_z", model.decode(z_rand)[0].cpu()),
        ]

    engine = KoePickEngine.from_config(
        EngineConfig(
            hf_checkpoint=DEFAULT_HF_CHECKPOINT,
            model_device=device,
            codec_device=device,
        )
    )
    asr = WhisperCERChecker(model_id="openai/whisper-base", device="cpu")

    print(f"\n[vae-audio] Synthesizing {len(cases)} comparison WAVs into {out_dir} ...")
    for name, emb in cases:
        emb_path = out_dir / f"{name}.speaker.safetensors"
        wav_path = out_dir / f"{name}.wav"
        save_speaker_embedding(emb, emb_path)
        engine.synthesize_from_embed(
            text=DEFAULT_TEST_TEXT,
            ref_embed_path=emb_path,
            output_wav=wav_path,
            seed=seed,
        )
        sig = check_audio_signal(wav_path)
        cer = asr.check(wav_path, DEFAULT_TEST_TEXT, max_cer=0.35)
        print(
            f"  {name:14s}: dur={sig.duration_sec:.2f}s rms={sig.rms:.4f} "
            f"cer={cer.cer:.4f} hyp={cer.hypothesis_norm!r}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpeakerVAE on merged speaker embeddings.")
    parser.add_argument("--metadata-path", default="data/anchors_merged_748/metadata.json")
    parser.add_argument("--output-ckpt", default="outputs/vae/speaker_vae.pt")
    parser.add_argument("--latent-dim", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kl-weight", type=float, default=2e-3)
    parser.add_argument("--cos-weight", type=float, default=0.5)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval-audio",
        action="store_true",
        help="Synthesize comparison WAVs (orig vs recon vs midpoint vs random z) after training.",
    )
    parser.add_argument("--eval-audio-dir", default="outputs/vae_eval")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    x_all, items = _load_dataset(Path(args.metadata_path))
    train_idx, val_idx = _stratified_split(items, val_ratio=args.val_ratio, seed=args.seed)
    print(f"[vae] Loaded {len(items)} embeddings {tuple(x_all.shape[1:])}: train={len(train_idx)}, val={len(val_idx)}")

    cfg = SpeakerVAEConfig(
        num_tokens=x_all.shape[1],
        token_dim=x_all.shape[2],
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )
    model = SpeakerVAE(cfg).to(args.device)
    model.set_normalization(x_all[train_idx].reshape(len(train_idx), -1).to(args.device))

    train_loader = DataLoader(
        TensorDataset(x_all[train_idx]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_cos = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        kl_scale = min(1.0, epoch / max(1, args.epochs // 3)) * args.kl_weight
        last_stats = {}
        for (xb,) in train_loader:
            xb = xb.to(args.device)
            x_norm = model.normalize(xb)
            recon_emb, recon_norm, mu, logvar = model(xb)
            loss, last_stats = compute_vae_loss(
                xb,
                recon_emb,
                recon_norm,
                x_norm,
                mu,
                logvar,
                kl_weight=kl_scale,
                cos_weight=args.cos_weight,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if epoch % 50 == 0 or epoch == args.epochs:
            val_metrics = _eval_split(model, x_all, items, val_idx, args.device)
            if val_metrics["cos_pool_mean"] > best_val_cos:
                best_val_cos = val_metrics["cos_pool_mean"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  epoch {epoch:3d}/{args.epochs} | loss={last_stats['loss']:.4f} "
                f"mse={last_stats['mse']:.4f} kl={last_stats['kl']:.3f} | "
                f"val_cos_pool={val_metrics['cos_pool_mean']:.4f} "
                f"val_edge_cos_pool={val_metrics.get('edge_cos_pool_mean', 0.0):.4f} "
                f"val_cos_flat={val_metrics['cos_flat_mean']:.4f} "
                f"mu_std={val_metrics['mu_std_mean']:.3f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    final_val = _eval_split(model, x_all, items, val_idx, args.device)
    final_train = _eval_split(model, x_all, items, train_idx, args.device)
    print(f"\n[vae] Final Train: {final_train}")
    print(f"[vae] Final Val  : {final_val}")

    save_vae_checkpoint(
        model,
        args.output_ckpt,
        metrics={"train": final_train, "val": final_val},
    )
    print(f"[vae] Saved checkpoint to {args.output_ckpt}")

    if args.eval_audio:
        _run_audio_eval(
            model,
            x_all,
            items,
            val_idx,
            out_dir=Path(args.eval_audio_dir),
            device=args.device,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
