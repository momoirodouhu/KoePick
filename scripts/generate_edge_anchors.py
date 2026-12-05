"""Generate edge-expansion speaker anchors with 2-stage QC and 3:5 pool ratio.

Stage 1 QC:
  - Waveform integrity (duration, RMS, peak, clipping, active speech ratio)
  - Whisper ASR Character Error Rate (CER) against reference text

Stage 2 QC:
  - Cosine similarity against all existing anchors + newly accepted edge anchors
    (rejects samples with max_similarity >= threshold as near-center/duplicate)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from koepick.audio_qc import (
    WhisperCERChecker,
    check_audio_signal,
    load_existing_speaker_vectors,
    max_speaker_similarity,
    normalize_speaker_vector,
)
from koepick.catalog import DEFAULT_ANCHOR_TEXT
from koepick.diversity import analyze_embedding_diversity
from koepick.edge_catalog import EdgeAnchorSpec, build_edge_catalog
from koepick.tts_engine import (
    DEFAULT_HF_CHECKPOINT,
    EngineConfig,
    KoePickEngine,
    load_speaker_embedding,
    save_speaker_embedding,
)

DEFAULT_EXISTING_METADATA = [
    "data/anchors_standard/metadata.json",
    "data/anchors_reserve_300/metadata.json",
    "data/anchors_40steps/metadata.json",
]


def _write_metadata(meta_path: Path, metadata: list[dict]) -> None:
    tmp_path = meta_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(meta_path)


def _load_edge_metadata(meta_path: Path) -> tuple[list[dict], list[torch.Tensor]]:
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


def _print_dry_run(specs: list[EdgeAnchorSpec], target_count: int) -> None:
    target_general = round(target_count * 3 / 8)
    target_female = target_count - target_general
    pools = Counter(s.pool for s in specs[:target_count])
    genders = Counter(s.gender for s in specs[:target_count])
    scores = Counter(s.atypicality_score for s in specs[:target_count])
    print(f"[dry-run] Target count={target_count} (general={target_general}, female={target_female})")
    print(f"[dry-run] First {target_count} pool counts: {dict(pools)}")
    print(f"[dry-run] First {target_count} gender counts: {dict(genders)}")
    print(f"[dry-run] Atypicality score distribution: {dict(sorted(scores.items(), reverse=True))}")
    print("[dry-run] Sample captions (top 3 atypical):")
    for s in specs[:3]:
        print(f"  - {s.anchor_id} (score={s.atypicality_score}): {s.caption}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate orthogonal edge-expansion anchors with 2-stage QC."
    )
    parser.add_argument("--hf-checkpoint", default=DEFAULT_HF_CHECKPOINT)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cuda", help="TTS model & codec device (cuda, cpu).")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--output-dir", default="data/anchors_edge")
    parser.add_argument(
        "--count",
        type=int,
        default=160,
        help="Target number of accepted edge anchors (preserves 3:5 general:female ratio).",
    )
    parser.add_argument(
        "--oversample-factor",
        type=float,
        default=2.5,
        help="Candidate pool multiplier to compensate for QC/similarity rejections.",
    )
    parser.add_argument(
        "--existing-metadata",
        nargs="+",
        default=DEFAULT_EXISTING_METADATA,
        help="Existing metadata.json paths forming the reference space (~600 anchors).",
    )
    parser.add_argument(
        "--similarity-mode",
        choices=["pooled", "flat"],
        default="pooled",
        help="Speaker vector mode for cosine similarity ('pooled' mean-768 or 'flat' 16*768).",
    )
    parser.add_argument(
        "--max-similarity",
        type=float,
        default=0.85,
        help="Reject samples whose max cosine similarity to existing/accepted >= threshold.",
    )
    parser.add_argument(
        "--max-cer",
        type=float,
        default=0.25,
        help="Maximum allowed Whisper ASR Character Error Rate (CER).",
    )
    parser.add_argument("--whisper-model", default="openai/whisper-base")
    parser.add_argument("--whisper-device", default="cpu")
    parser.add_argument("--skip-asr", action="store_true", help="Skip Whisper CER check.")
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Seed perturbation retries per candidate on QC/similarity failure.",
    )
    parser.add_argument("--max-new", type=int, default=None, help="Stop after N new accepted.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing metadata.json.")
    parser.add_argument(
        "--skip-rejected",
        action="store_true",
        help="Also skip anchor_ids present in <output-dir>/rejected/*.wav when resuming.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print catalog stats and exit.")
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--extract-seconds", type=float, default=2.5)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--text", default=DEFAULT_ANCHOR_TEXT)
    args = parser.parse_args()

    target_general = round(args.count * 3 / 8)
    target_female = args.count - target_general
    candidate_count = max(args.count, math.ceil(args.count * args.oversample_factor))
    all_candidates = build_edge_catalog(total_count=candidate_count, prioritize_atypical=True)

    if args.dry_run:
        _print_dry_run(all_candidates, args.count)
        return

    out_dir = Path(args.output_dir)
    wav_dir = out_dir / "wavs"
    embed_dir = out_dir / "embeddings"
    meta_path = out_dir / "metadata.json"
    wav_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)

    # Load reference space (existing ~600 anchors)
    ref_paths = [Path(p) for p in args.existing_metadata]
    ref_ids, ref_matrix = load_existing_speaker_vectors(ref_paths, mode=args.similarity_mode)
    print(f"[edge] Loaded {len(ref_ids)} reference embeddings (mode={args.similarity_mode}).")

    if args.resume:
        metadata, edge_embs = _load_edge_metadata(meta_path)
        done_ids = {m["anchor_id"] for m in metadata}
        if args.skip_rejected:
            rejected_dir = out_dir / "rejected"
            if rejected_dir.is_dir():
                rej_ids = {p.stem for p in rejected_dir.glob("*.wav")}
                done_ids |= rej_ids
                print(f"[edge] Skipping {len(rej_ids)} rejected anchor_id(s).")
        for m, emb in zip(metadata, edge_embs, strict=True):
            vec = normalize_speaker_vector(emb, mode=args.similarity_mode)[None, :]
            ref_matrix = vec if ref_matrix.size == 0 else np.vstack([ref_matrix, vec])
            ref_ids.append(m["anchor_id"])
    else:
        metadata = []
        edge_embs = []
        done_ids = set()

    accepted_general = sum(1 for m in metadata if m.get("pool") == "general")
    accepted_female = sum(1 for m in metadata if m.get("pool") == "female")
    print(
        f"[edge] Current accepted: total={len(metadata)} "
        f"(general={accepted_general}/{target_general}, female={accepted_female}/{target_female})"
    )

    if accepted_general >= target_general and accepted_female >= target_female:
        print("[edge] Target counts already reached.")
        return

    general_queue = [s for s in all_candidates if s.pool == "general" and s.anchor_id not in done_ids]
    female_queue = [s for s in all_candidates if s.pool == "female" and s.anchor_id not in done_ids]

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
    sr = engine.runtime.codec.sample_rate
    hop = int(engine.runtime.codec.model.hop_length)
    target_latent_frames = math.ceil((args.extract_seconds * sr) / hop)
    print(f"[edge] target_latent_frames={target_latent_frames} ({args.extract_seconds}s)")

    asr_checker = (
        None
        if args.skip_asr
        else WhisperCERChecker(model_id=args.whisper_model, device=args.whisper_device)
    )

    newly_accepted = 0
    rejected_signal = 0
    rejected_asr = 0
    rejected_sim = 0

    def _next_spec() -> EdgeAnchorSpec | None:
        need_g = accepted_general < target_general and len(general_queue) > 0
        need_f = accepted_female < target_female and len(female_queue) > 0
        if not need_g and not need_f:
            return None
        if need_g and need_f:
            # Maintain 3:5 ratio dynamically
            g_ratio = accepted_general / 3.0
            f_ratio = accepted_female / 5.0
            return general_queue.pop(0) if g_ratio <= f_ratio else female_queue.pop(0)
        return general_queue.pop(0) if need_g else female_queue.pop(0)

    while (args.max_new is None or newly_accepted < args.max_new):
        spec = _next_spec()
        if spec is None:
            break

        wav_path = wav_dir / f"{spec.anchor_id}.wav"
        embed_path = embed_dir / f"{spec.anchor_id}.speaker.safetensors"
        base_seed = args.seed + spec.seed_offset + len(metadata) + newly_accepted
        print(
            f"[edge] Candidate {spec.anchor_id} (pool={spec.pool}, "
            f"atypical={spec.atypicality_score}) ...",
            flush=True,
        )

        accepted_emb: torch.Tensor | None = None
        qc_info: dict = {}

        for attempt in range(max(1, args.retries)):
            attempt_seed = base_seed + attempt * 10007
            engine.synthesize_voicedesign(
                text=args.text,
                caption=spec.caption,
                output_wav=wav_path,
                seconds=args.seconds,
                num_steps=args.num_steps,
                seed=attempt_seed,
            )

            # Stage 1a: Signal integrity check
            sig = check_audio_signal(wav_path)
            if not sig.passed:
                rejected_signal += 1
                print(f"  [QC-signal] attempt {attempt + 1} failed: {sig.reason}", flush=True)
                continue

            # Stage 1b: Whisper ASR CER check
            cer_val = 0.0
            hyp_text = ""
            if asr_checker is not None:
                asr = asr_checker.check(wav_path, args.text, max_cer=args.max_cer)
                cer_val = asr.cer
                hyp_text = asr.hypothesis_raw
                if not asr.passed:
                    rejected_asr += 1
                    print(
                        f"  [QC-ASR] attempt {attempt + 1} failed: "
                        f"CER={asr.cer:.3f} > {args.max_cer:.3f} (hyp={asr.hypothesis_norm!r})",
                        flush=True,
                    )
                    continue

            # Stage 2: Speaker embedding extraction & similarity cutoff
            emb = engine.extract_speaker_embedding(
                wav_path, target_latent_frames=target_latent_frames
            )
            max_sim, best_idx = max_speaker_similarity(
                emb, ref_matrix, mode=args.similarity_mode
            )
            closest_id = ref_ids[best_idx] if best_idx is not None else None
            if max_sim >= args.max_similarity:
                rejected_sim += 1
                print(
                    f"  [QC-sim] attempt {attempt + 1} too close to {closest_id} "
                    f"(cos={max_sim:.4f} >= {args.max_similarity:.4f})",
                    flush=True,
                )
                continue

            accepted_emb = emb
            qc_info = {
                "seed": attempt_seed,
                "duration_sec": round(sig.duration_sec, 3),
                "rms": round(sig.rms, 5),
                "peak": round(sig.peak, 5),
                "cer": round(cer_val, 4),
                "asr_hyp": hyp_text,
                "max_sim": round(max_sim, 4),
                "closest_id": closest_id,
            }
            break

        if accepted_emb is None:
            if wav_path.is_file():
                wav_path.unlink()
            print(f"  -> discarded {spec.anchor_id}", flush=True)
            continue

        save_speaker_embedding(accepted_emb, embed_path)
        vec = normalize_speaker_vector(accepted_emb, mode=args.similarity_mode)[None, :]
        ref_matrix = vec if ref_matrix.size == 0 else np.vstack([ref_matrix, vec])
        ref_ids.append(spec.anchor_id)

        entry = spec.to_dict()
        entry["wav_path"] = wav_path.as_posix()
        entry["embed_path"] = embed_path.as_posix()
        entry["shape"] = list(accepted_emb.shape)
        entry["qc"] = qc_info
        metadata.append(entry)
        edge_embs.append(accepted_emb)
        newly_accepted += 1
        if spec.pool == "general":
            accepted_general += 1
        else:
            accepted_female += 1

        _write_metadata(meta_path, metadata)
        print(
            f"  -> ACCEPTED ({accepted_general}/{target_general} gen, "
            f"{accepted_female}/{target_female} fem) "
            f"max_sim={qc_info['max_sim']} cer={qc_info['cer']}",
            flush=True,
        )

        if args.device == "cuda" and (newly_accepted % 10 == 0) and torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        f"[edge] Done: newly_accepted={newly_accepted}, total={len(metadata)} "
        f"(general={accepted_general}, female={accepted_female}), "
        f"rejected(signal={rejected_signal}, asr={rejected_asr}, sim={rejected_sim})"
    )
    if len(edge_embs) >= 2:
        report = analyze_embedding_diversity(
            edge_embs,
            [m["anchor_id"] for m in metadata],
            similarity_threshold=args.max_similarity,
        )
        print(
            f"[edge-diversity] count={report.count} "
            f"mean_sim={report.mean_pairwise_similarity:.4f} "
            f"median_nn={report.median_nearest_neighbor_similarity:.4f}"
        )


if __name__ == "__main__":
    main()
