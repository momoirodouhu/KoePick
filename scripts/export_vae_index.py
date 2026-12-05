"""Export a lightweight VAE region profile JSON (`assets/vae_profile.json`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from koepick.tts_engine import load_speaker_embedding
from koepick.vae import load_vae_checkpoint
from koepick.voice_space import VoiceSpace, build_vae_profile_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export lightweight VAE region profile JSON (condition mean/std)."
    )
    parser.add_argument(
        "--metadata-path",
        default="data/anchors_merged_748/metadata.json",
        help="Input anchor metadata.json containing embed_path entries.",
    )
    parser.add_argument(
        "--vae-ckpt",
        default="outputs/vae/speaker_vae.pt",
        help="Trained SpeakerVAE checkpoint (.pt).",
    )
    parser.add_argument(
        "--output",
        default="assets/vae_profile.json",
        help="Output JSON path (default: assets/vae_profile.json).",
    )
    args = parser.parse_args()

    items = json.loads(Path(args.metadata_path).read_text(encoding="utf-8"))
    embeddings = [load_speaker_embedding(item["embed_path"]) for item in items]
    vae, _ = load_vae_checkpoint(args.vae_ckpt, device="cpu")
    payload = build_vae_profile_payload(items, embeddings, vae)

    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    space = VoiceSpace.from_vae_profile(out_file, vae_ckpt=args.vae_ckpt)
    size_kb = out_file.stat().st_size / 1024.0
    print(
        f"[export-vae] regions={len(space.region_labels)} latent_dim={space.latent_dim} "
        f"-> {out_file} ({size_kb:.1f} KB)"
    )


if __name__ == "__main__":
    main()
