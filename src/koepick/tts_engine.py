"""Wrapper around Irodori-TTS InferenceRuntime for KoePick."""

from __future__ import annotations

import io
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file, save_file

if TYPE_CHECKING:
    from irodori_tts.inference_runtime import InferenceRuntime

DEFAULT_HF_CHECKPOINT = "phasefield-audio/Irodori-TTS-v4.1-Anime/int8-dynamic"

_NOISY_WATERMARK_SUBSTRINGS = (
    "Reducing the sampling rate of the original audio",
    "Using the default SDR of 47 dB",
)


class _FilteredStream(io.TextIOBase):
    """Stream wrapper that drops known noisy watermark warnings while preserving other output."""

    def __init__(self, wrapped: io.TextIOBase) -> None:
        self._wrapped = wrapped
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if not any(msg in line for msg in _NOISY_WATERMARK_SUBSTRINGS):
                self._wrapped.write(line + "\n")
        return len(s)

    def flush(self) -> None:
        if self._buf and not any(msg in self._buf for msg in _NOISY_WATERMARK_SUBSTRINGS):
            self._wrapped.write(self._buf)
        self._buf = ""
        self._wrapped.flush()


@contextmanager
def _suppress_silentcipher_noise() -> Iterator[None]:
    """Filter repetitive SilentCipher console warnings during synthesis."""
    old_out, old_err = sys.stdout, sys.stderr
    filtered_out = _FilteredStream(old_out)
    filtered_err = _FilteredStream(old_err)
    sys.stdout = filtered_out  # type: ignore[assignment]
    sys.stderr = filtered_err  # type: ignore[assignment]
    try:
        yield
    finally:
        filtered_out.flush()
        filtered_err.flush()
        sys.stdout = old_out
        sys.stderr = old_err


@dataclass
class EngineConfig:
    """Configuration for loading the Irodori-TTS runtime."""

    hf_checkpoint: str | None = DEFAULT_HF_CHECKPOINT
    checkpoint: str | None = None
    model_device: str | None = None
    codec_device: str | None = None
    model_precision: str = "fp32"
    codec_precision: str = "fp32"


class KoePickEngine:
    """High-level interface for VoiceDesign, speaker embedding extraction, and synthesis."""

    def __init__(self, runtime: InferenceRuntime) -> None:
        self.runtime = runtime

    @classmethod
    def from_config(cls, config: EngineConfig) -> KoePickEngine:
        """Load an InferenceRuntime from an EngineConfig."""
        from irodori_tts.inference_runtime import (
            InferenceRuntime,
            RuntimeKey,
            default_runtime_device,
            download_hf_checkpoint,
        )

        if config.checkpoint is not None:
            ckpt_path = str(Path(config.checkpoint).expanduser())
        elif config.hf_checkpoint is not None:
            ckpt_path = download_hf_checkpoint(config.hf_checkpoint)
        else:
            raise ValueError("Either checkpoint or hf_checkpoint must be provided.")

        model_device = config.model_device or default_runtime_device()
        codec_device = config.codec_device or default_runtime_device()
        runtime = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=ckpt_path,
                model_device=model_device,
                codec_device=codec_device,
                model_precision=config.model_precision,
                codec_precision=config.codec_precision,
            )
        )
        return cls(runtime)

    def synthesize_voicedesign(
        self,
        *,
        text: str,
        caption: str,
        output_wav: str | Path,
        seconds: float | None = None,
        num_steps: int | None = None,
        seed: int | None = None,
    ) -> Path:
        """Generate audio purely from text + caption (`--no-ref`) for anchor creation."""
        from irodori_tts.inference_runtime import SamplingRequest, save_wav

        req = SamplingRequest(
            text=text,
            caption=caption,
            no_ref=True,
            seconds=seconds,
            num_steps=num_steps,
            seed=seed,
        )
        with _suppress_silentcipher_noise():
            result = self.runtime.synthesize(req)
        out_path = Path(output_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_wav(out_path, result.audio, result.sample_rate)
        return out_path

    def extract_speaker_embedding(
        self,
        ref_wav: str | Path,
        *,
        target_latent_frames: int | None = None,
    ) -> torch.Tensor:
        """Extract speaker_state `(S, D)` from a reference WAV via `encode_conditions`.

        If `target_latent_frames` is given, `ref_latent` is cropped or zero-padded to
        exactly that length before encoding so all extracted embeddings share a
        fixed token count `S = ceil(target_latent_frames / speaker_patch_size)`.
        """
        from irodori_tts.inference_runtime import SamplingRequest

        req = SamplingRequest(text="dummy", ref_wav=str(ref_wav))
        ref_latent, ref_mask = self.runtime._load_reference_latent(
            req=req, batch_size=1, messages=[]
        )

        if target_latent_frames is not None:
            cur_len = ref_latent.shape[1]
            if cur_len > target_latent_frames:
                ref_latent = ref_latent[:, :target_latent_frames, :]
                ref_mask = ref_mask[:, :target_latent_frames]
            elif cur_len < target_latent_frames:
                pad_len = target_latent_frames - cur_len
                pad_lat = torch.zeros(
                    (1, pad_len, ref_latent.shape[2]),
                    dtype=ref_latent.dtype,
                    device=ref_latent.device,
                )
                pad_mask = torch.zeros(
                    (1, pad_len), dtype=ref_mask.dtype, device=ref_mask.device
                )
                ref_latent = torch.cat([ref_latent, pad_lat], dim=1)
                ref_mask = torch.cat([ref_mask, pad_mask], dim=1)

        device = self.runtime.model_device
        with torch.inference_mode():
            _, _, speaker_state, speaker_mask, _, _ = self.runtime.model.encode_conditions(
                text_input_ids=torch.zeros((1, 1), dtype=torch.long, device=device),
                text_mask=torch.ones((1, 1), dtype=torch.bool, device=device),
                ref_latent=ref_latent,
                ref_mask=ref_mask,
                caption_input_ids=torch.zeros((1, 1), dtype=torch.long, device=device),
                caption_mask=torch.zeros((1, 1), dtype=torch.bool, device=device),
            )
        valid = speaker_state[0, speaker_mask[0]].contiguous().cpu()
        return valid

    def synthesize_from_embed(
        self,
        *,
        text: str,
        ref_embed_path: str | Path,
        output_wav: str | Path,
        caption: str | None = None,
        speaker_kv_scale: float | None = None,
        seconds: float | None = None,
        num_steps: int | None = None,
        seed: int | None = None,
    ) -> Path:
        """Synthesize speech conditioned on a `.speaker.safetensors` file."""
        from irodori_tts.inference_runtime import SamplingRequest, save_wav

        req = SamplingRequest(
            text=text,
            ref_embed=str(ref_embed_path),
            caption=caption,
            speaker_kv_scale=speaker_kv_scale,
            seconds=seconds,
            num_steps=num_steps,
            seed=seed,
        )
        with _suppress_silentcipher_noise():
            result = self.runtime.synthesize(req)
        out_path = Path(output_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_wav(out_path, result.audio, result.sample_rate)
        return out_path


def save_speaker_embedding(embedding: torch.Tensor, path: str | Path) -> Path:
    """Save a `(S, D)` speaker embedding tensor in `.speaker.safetensors` format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"speaker_embedding": embedding.contiguous().cpu()}, str(out_path))
    return out_path


def load_speaker_embedding(path: str | Path) -> torch.Tensor:
    """Load a `(S, D)` speaker embedding tensor from a `.speaker.safetensors` file."""
    tensors = load_file(str(path))
    if "speaker_embedding" not in tensors:
        raise KeyError(f"'speaker_embedding' key not found in {path}")
    return tensors["speaker_embedding"]
