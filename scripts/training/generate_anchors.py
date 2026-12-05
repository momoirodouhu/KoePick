"""Generate neutral anchor voices and extract fixed-shape `.speaker.safetensors`."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from koepick.catalog import CATALOG_PRESETS, DEFAULT_ANCHOR_TEXT, build_anchor_catalog
from koepick.diversity import (
    analyze_embedding_diversity,
    max_cosine_similarity,
    normalize_embedding,
    stack_normalized_embeddings,
)
from koepick.tts_engine import (
    DEFAULT_HF_CHECKPOINT,
    EngineConfig,
    KoePickEngine,
    load_speaker_embedding,
    save_speaker_embedding,
)


def _write_metadata(meta_path: Path, metadata: list[dict]) -> None:
    tmp_path = meta_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(meta_path)


def _load_existing_metadata(meta_path: Path) -> tuple[list[dict], list[torch.Tensor]]:
    if not meta_path.is_file():
        return [], []
    raw_items = json.loads(meta_path.read_text(encoding="utf-8"))
    valid_items: list[dict] = []
    embeddings: list[torch.Tensor] = []
    for item in raw_items:
        embed_path = Path(item["embed_path"])
        if embed_path.is_file():
            valid_items.append(item)
            embeddings.append(load_speaker_embedding(embed_path))
    return valid_items, embeddings


def _print_diversity_report(
    embeddings: list[torch.Tensor],
    ids: list[str],
    threshold: float,
) -> None:
    report = analyze_embedding_diversity(embeddings, ids, similarity_threshold=threshold)
    print(
        f"[diversity] count={report.count} "
        f"mean_sim={report.mean_pairwise_similarity:.4f} "
        f"min_sim={report.min_pairwise_similarity:.4f} "
        f"max_sim={report.max_pairwise_similarity:.4f} "
        f"median_nn_sim={report.median_nearest_neighbor_similarity:.4f}"
    )
    if report.near_duplicate_pairs:
        print(
            f"[diversity] Found {len(report.near_duplicate_pairs)} pair(s) >= {threshold:.3f}:"
        )
        for pair in report.near_duplicate_pairs[:20]:
            print(f"  - {pair.anchor_a} <-> {pair.anchor_b}: {pair.similarity:.4f}")
    else:
        print(f"[diversity] No pairs >= {threshold:.3f}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate neutral anchor voices for KoePick.")
    parser.add_argument("--hf-checkpoint", default=DEFAULT_HF_CHECKPOINT)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cpu", help="Model & codec device (cuda, mps, cpu).")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--output-dir", default="data/anchors")
    parser.add_argument(
        "--preset",
        choices=sorted(CATALOG_PRESETS),
        default="standard",
        help="Catalog preset: compact (54), standard (243), or wide (324).",
    )
    parser.add_argument(
        "--seed-variants",
        type=int,
        default=1,
        help="Number of seed variants per catalog entry (>= 1).",
    )
    parser.add_argument(
        "--female-heavy",
        action="store_true",
        help="Prioritize female (young/adult) with extra seed variants, then mature/neutral/male.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit catalog slice size.")
    parser.add_argument(
        "--max-new",
        type=int,
        default=None,
        help="Generate at most N new anchors in this run (useful with --resume).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing metadata.json, skipping completed anchor_ids.",
    )
    parser.add_argument(
        "--anchor-ids",
        nargs="+",
        default=None,
        help="Optional specific anchor_ids to generate.",
    )
    parser.add_argument(
        "--max-similarity",
        type=float,
        default=0.92,
        help="Reject/retry anchors whose cosine similarity to existing anchors >= threshold (<=0 or >=1 disables).",
    )
    parser.add_argument(
        "--diversity-retries",
        type=int,
        default=2,
        help="Retries with perturbed seeds when an anchor exceeds --max-similarity.",
    )
    parser.add_argument(
        "--check-diversity",
        action="store_true",
        help="Only check diversity of existing metadata.json and exit.",
    )
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--extract-seconds", type=float, default=2.5)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text", default=DEFAULT_ANCHOR_TEXT)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    wav_dir = out_dir / "wavs"
    embed_dir = out_dir / "embeddings"
    meta_path = out_dir / "metadata.json"

    if args.check_diversity:
        existing_meta, existing_embs = _load_existing_metadata(meta_path)
        if not existing_meta:
            print(f"[diversity] No metadata found at {meta_path}")
            return
        _print_diversity_report(
            existing_embs,
            [m["anchor_id"] for m in existing_meta],
            threshold=args.max_similarity if 0.0 < args.max_similarity < 1.0 else 0.92,
        )
        return

    wav_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)

    if args.female_heavy:
        primary_variants = max(3, args.seed_variants)
        all_primary = build_anchor_catalog(preset=args.preset, seed_variants=primary_variants)
        female_ya = [
            s for s in all_primary if s.gender == "female" and s.age in ("young", "adult")
        ]
        all_rest = build_anchor_catalog(preset=args.preset, seed_variants=1)
        female_mature = [
            s for s in all_rest if s.gender == "female" and s.age == "mature"
        ]
        other_ya = [
            s for s in all_rest if s.gender != "female" and s.age in ("young", "adult")
        ]
        other_mature = [
            s for s in all_rest if s.gender != "female" and s.age == "mature"
        ]
        specs = female_ya + female_mature + other_ya + other_mature
    else:
        specs = build_anchor_catalog(preset=args.preset, seed_variants=args.seed_variants)
    if args.anchor_ids:
        wanted = set(args.anchor_ids)
        specs = [s for s in specs if s.anchor_id in wanted]
    if args.limit is not None:
        specs = specs[: args.limit]

    if args.resume:
        metadata, existing_embs = _load_existing_metadata(meta_path)
        done_ids = {m["anchor_id"] for m in metadata}
        pending_specs = [s for s in specs if s.anchor_id not in done_ids]
        print(
            f"[anchors] Resume enabled: {len(metadata)} existing, "
            f"{len(pending_specs)} pending out of {len(specs)}."
        )
    else:
        metadata = []
        existing_embs = []
        pending_specs = specs

    if args.max_new is not None:
        pending_specs = pending_specs[: args.max_new]

    if not pending_specs:
        print("[anchors] Nothing new to generate.")
        if existing_embs:
            _print_diversity_report(
                existing_embs,
                [m["anchor_id"] for m in metadata],
                threshold=args.max_similarity if 0.0 < args.max_similarity < 1.0 else 0.92,
            )
        return

    engine = KoePickEngine.from_config(
        EngineConfig(
            hf_checkpoint=None if args.checkpoint else args.hf_checkpoint,
            checkpoint=args.checkpoint,
            model_device=args.device,
            codec_device=args.device,
            model_precision=args.precision,
            codec_precision=args.precision,
        )
    )

    # Compute fixed latent frame count corresponding to `args.extract_seconds`
    sr = engine.runtime.codec.sample_rate
    hop = int(engine.runtime.codec.model.hop_length)
    target_latent_frames = math.ceil((args.extract_seconds * sr) / hop)
    print(f"[anchors] target_latent_frames={target_latent_frames} ({args.extract_seconds}s)")

    unit_matrix = stack_normalized_embeddings(existing_embs)
    diversity_enabled = 0.0 < args.max_similarity < 1.0
    generated_count = 0
    skipped_similar = 0

    for idx, spec in enumerate(pending_specs):
        wav_path = wav_dir / f"{spec.anchor_id}.wav"
        embed_path = embed_dir / f"{spec.anchor_id}.speaker.safetensors"
        base_seed = args.seed + spec.seed_offset + len(metadata) + idx
        print(f"[{idx + 1}/{len(pending_specs)}] Generating {spec.anchor_id} ...", flush=True)

        accepted_emb: torch.Tensor | None = None
        max_attempts = (1 + max(0, args.diversity_retries)) if diversity_enabled else 1
        for attempt in range(max_attempts):
            attempt_seed = base_seed + attempt * 10000
            engine.synthesize_voicedesign(
                text=args.text,
                caption=spec.caption,
                output_wav=wav_path,
                seconds=args.seconds,
                num_steps=args.num_steps,
                seed=attempt_seed,
            )
            emb = engine.extract_speaker_embedding(
                wav_path, target_latent_frames=target_latent_frames
            )

            if diversity_enabled and unit_matrix.size > 0:
                sim, best_idx = max_cosine_similarity(emb, unit_matrix)
                if sim >= args.max_similarity:
                    closest_id = metadata[best_idx]["anchor_id"] if best_idx is not None else "?"
                    print(
                        f"  [diversity] attempt {attempt + 1}/{max_attempts} too similar to "
                        f"{closest_id} (cos={sim:.4f} >= {args.max_similarity:.4f})",
                        flush=True,
                    )
                    continue

            accepted_emb = emb
            break

        if accepted_emb is None:
            skipped_similar += 1
            if wav_path.is_file():
                wav_path.unlink()
            print(f"  -> skipped {spec.anchor_id} (exceeded similarity threshold)", flush=True)
            continue

        save_speaker_embedding(accepted_emb, embed_path)
        vec = normalize_embedding(accepted_emb)[None, :]
        unit_matrix = vec if unit_matrix.size == 0 else np.vstack([unit_matrix, vec])

        entry = spec.to_dict()
        entry["wav_path"] = wav_path.as_posix()
        entry["embed_path"] = embed_path.as_posix()
        entry["shape"] = list(accepted_emb.shape)
        metadata.append(entry)
        existing_embs.append(accepted_emb)
        generated_count += 1

        _write_metadata(meta_path, metadata)
        print(f"  -> saved {embed_path} shape={tuple(accepted_emb.shape)}", flush=True)

        if args.device == "cuda" and (generated_count % 10 == 0) and torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        f"[anchors] Done: generated={generated_count}, skipped_similar={skipped_similar}, "
        f"total_in_metadata={len(metadata)} ({meta_path})"
    )
    if len(existing_embs) >= 2:
        _print_diversity_report(
            existing_embs,
            [m["anchor_id"] for m in metadata],
            threshold=args.max_similarity if diversity_enabled else 0.92,
        )


if __name__ == "__main__":
    main()
