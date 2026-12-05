"""Launch the KoePick Gradio Web UI (VAE profile mode)."""

from __future__ import annotations

import argparse
from pathlib import Path

from koepick.app import KoePickSession, build_gradio_app
from koepick.catalog import DEFAULT_TEST_TEXT
from koepick.prefetch import EngineSynthesizer, MockSynthesizer, PrefetchAudioQueue
from koepick.tts_engine import DEFAULT_HF_CHECKPOINT, EngineConfig, KoePickEngine
from koepick.voice_space import VoiceSpace

DEFAULT_VAE_PROFILE_PATH = "assets/vae_profile.json"
DEFAULT_VAE_CKPT_PATH = "assets/speaker_vae.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KoePick Gradio UI.")
    parser.add_argument(
        "--profile-path",
        default=DEFAULT_VAE_PROFILE_PATH,
        help="Path to VAE region profile JSON (default: assets/vae_profile.json).",
    )
    parser.add_argument(
        "--vae-ckpt",
        default=DEFAULT_VAE_CKPT_PATH,
        help="Path to SpeakerVAE checkpoint (.pt) (default: assets/speaker_vae.pt).",
    )
    parser.add_argument("--hf-checkpoint", default=DEFAULT_HF_CHECKPOINT)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cpu", help="cuda, mps, or cpu.")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--probe-text", default=DEFAULT_TEST_TEXT)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use fast mock tone synthesizer instead of loading Irodori-TTS.",
    )
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()

    profile_path = Path(args.profile_path)
    vae_ckpt = Path(args.vae_ckpt)
    if not profile_path.is_file():
        raise FileNotFoundError(f"VAE profile JSON not found: {profile_path}")
    if not vae_ckpt.is_file():
        raise FileNotFoundError(f"SpeakerVAE checkpoint not found: {vae_ckpt}")

    space = VoiceSpace.from_vae_profile(profile_path, vae_ckpt=vae_ckpt)
    if args.mock:
        synthesizer = MockSynthesizer()
    else:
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
        synthesizer = EngineSynthesizer(engine, num_steps=args.num_steps)

    queue = PrefetchAudioQueue(space, synthesizer)
    session = KoePickSession(space, queue, probe_text=args.probe_text)
    demo = build_gradio_app(session)
    try:
        demo.launch(server_name=args.server_name, server_port=args.server_port)
    finally:
        queue.shutdown()


if __name__ == "__main__":
    main()
