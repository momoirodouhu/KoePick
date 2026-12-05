"""Step 1 verification: SLERP interpolation + --ref-embed + --caption overlay test."""

from __future__ import annotations

import argparse
from pathlib import Path

from koepick.catalog import DEFAULT_TEST_TEXT
from koepick.interpolation import check_embedding_health, slerp_embeddings
from koepick.tts_engine import (
    DEFAULT_HF_CHECKPOINT,
    EngineConfig,
    KoePickEngine,
    load_speaker_embedding,
    save_speaker_embedding,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test SLERP interpolation and caption overlay.")
    parser.add_argument("--embed-a", required=True, help="First .speaker.safetensors path.")
    parser.add_argument("--embed-b", required=True, help="Second .speaker.safetensors path.")
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=[0.0, 0.5, 1.0],
        help="SLERP interpolation weights t in [0, 1].",
    )
    parser.add_argument("--text", default=DEFAULT_TEST_TEXT)
    parser.add_argument("--caption", default="嬉しそうに、少し弾んだ明るい声で")
    parser.add_argument("--speaker-kv-scale", type=float, default=1.2)
    parser.add_argument("--hf-checkpoint", default=DEFAULT_HF_CHECKPOINT)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", default="outputs/step1_slerp")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    emb_a = load_speaker_embedding(args.embed_a)
    emb_b = load_speaker_embedding(args.embed_b)
    print(f"[slerp] emb_a shape={tuple(emb_a.shape)}, emb_b shape={tuple(emb_b.shape)}")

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

    for t in args.weights:
        interp = slerp_embeddings(emb_a, emb_b, t)
        health = check_embedding_health(interp)
        print(f"[slerp] t={t:.2f} health={health}")
        if health["has_nan"] or health["has_inf"]:
            raise RuntimeError(f"Unhealthy embedding at t={t}: {health}")

        tag = f"t{t:.2f}".replace(".", "_")
        embed_path = save_speaker_embedding(interp, out_dir / f"slerp_{tag}.speaker.safetensors")

        neutral_wav = out_dir / f"slerp_{tag}_neutral.wav"
        engine.synthesize_from_embed(
            text=args.text,
            ref_embed_path=embed_path,
            output_wav=neutral_wav,
            seconds=args.seconds,
            num_steps=args.num_steps,
            seed=args.seed,
        )
        print(f"  -> neutral wav: {neutral_wav}")

        if abs(t - 0.5) < 1e-6 and args.caption:
            styled_wav = out_dir / f"slerp_{tag}_captioned.wav"
            engine.synthesize_from_embed(
                text=args.text,
                ref_embed_path=embed_path,
                output_wav=styled_wav,
                caption=args.caption,
                speaker_kv_scale=args.speaker_kv_scale,
                seconds=args.seconds,
                num_steps=args.num_steps,
                seed=args.seed,
            )
            print(f"  -> captioned wav (kv_scale={args.speaker_kv_scale}): {styled_wav}")


if __name__ == "__main__":
    main()
