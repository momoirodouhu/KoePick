"""Audio quality control (signal integrity, Whisper ASR CER) and edge similarity filtering."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf
import torch

from koepick.tts_engine import load_speaker_embedding

SimilarityMode = Literal["pooled", "flat"]

_JA_PUNCT_RE = re.compile(r"[、。！？「」『』（）()［］\[\]・…,.!?\s　]+")


@dataclass(frozen=True)
class SignalQCResult:
    """Result of basic waveform integrity checks (silence, clipping, active ratio)."""

    passed: bool
    reason: str
    duration_sec: float
    rms: float
    peak: float
    clipping_ratio: float
    active_ratio: float


@dataclass(frozen=True)
class ASRQCResult:
    """Result of ASR transcription and Character Error Rate (CER) check."""

    passed: bool
    cer: float
    reference_norm: str
    hypothesis_raw: str
    hypothesis_norm: str


def normalize_ja_text(text: str) -> str:
    """Normalize Japanese text by stripping whitespace and punctuation for CER."""
    return _JA_PUNCT_RE.sub("", text).strip()


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (Levenshtein edit distance / len(ref_norm))."""
    ref = normalize_ja_text(reference)
    hyp = normalize_ja_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    if not hyp:
        return 1.0

    # Standard dynamic-programming Levenshtein distance
    prev = list(range(len(hyp) + 1))
    for i, r_ch in enumerate(ref, start=1):
        curr = [i]
        for j, h_ch in enumerate(hyp, start=1):
            cost = 0 if r_ch == h_ch else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return float(prev[-1]) / float(len(ref))


def check_audio_signal(
    wav_path: str | Path,
    *,
    min_duration: float = 1.5,
    max_duration: float = 15.0,
    min_rms: float = 0.005,
    min_peak: float = 0.02,
    max_clipping_ratio: float = 0.005,
    min_active_ratio: float = 0.25,
) -> SignalQCResult:
    """Inspect a WAV file for silence, truncation, or clipping artifacts."""
    audio, sr = sf.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    if len(audio) == 0 or sr <= 0:
        return SignalQCResult(
            passed=False,
            reason="empty_audio",
            duration_sec=0.0,
            rms=0.0,
            peak=0.0,
            clipping_ratio=0.0,
            active_ratio=0.0,
        )

    duration = float(len(audio)) / float(sr)
    rms = float(np.sqrt(np.mean(audio**2)))
    abs_audio = np.abs(audio)
    peak = float(np.max(abs_audio))
    clipping_ratio = float(np.mean(abs_audio >= 0.999))

    frame_rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    active_thresh = max(0.003, rms * 0.2)
    active_ratio = float(np.mean(frame_rms > active_thresh)) if len(frame_rms) > 0 else 0.0

    if duration < min_duration:
        reason = f"too_short ({duration:.2f}s < {min_duration:.2f}s)"
        passed = False
    elif duration > max_duration:
        reason = f"too_long ({duration:.2f}s > {max_duration:.2f}s)"
        passed = False
    elif rms < min_rms or peak < min_peak:
        reason = f"near_silence (rms={rms:.4f}, peak={peak:.4f})"
        passed = False
    elif clipping_ratio > max_clipping_ratio:
        reason = f"clipping (ratio={clipping_ratio:.4f} > {max_clipping_ratio:.4f})"
        passed = False
    elif active_ratio < min_active_ratio:
        reason = f"low_active_ratio ({active_ratio:.2f} < {min_active_ratio:.2f})"
        passed = False
    else:
        reason = "ok"
        passed = True

    return SignalQCResult(
        passed=passed,
        reason=reason,
        duration_sec=duration,
        rms=rms,
        peak=peak,
        clipping_ratio=clipping_ratio,
        active_ratio=active_ratio,
    )


class WhisperCERChecker:
    """Lazy-loading Whisper ASR checker using Hugging Face `transformers`."""

    def __init__(
        self,
        model_id: str = "openai/whisper-base",
        *,
        device: str = "cpu",
        language: str = "ja",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.language = language
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        ).to(self.device)
        self._model.eval()

    def transcribe(self, wav_path: str | Path) -> str:
        """Transcribe a WAV file to Japanese text."""
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        audio, sr = sf.read(str(wav_path))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float32)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        inputs = self._processor(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(
            device=self.device, dtype=self._model.dtype
        )
        with torch.inference_mode():
            predicted_ids = self._model.generate(
                input_features,
                language=self.language,
                task="transcribe",
            )
        text = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return text.strip()

    def check(self, wav_path: str | Path, reference_text: str, *, max_cer: float = 0.25) -> ASRQCResult:
        """Transcribe `wav_path` and verify CER against `reference_text`."""
        hyp_raw = self.transcribe(wav_path)
        cer = compute_cer(reference_text, hyp_raw)
        return ASRQCResult(
            passed=cer <= max_cer,
            cer=cer,
            reference_norm=normalize_ja_text(reference_text),
            hypothesis_raw=hyp_raw,
            hypothesis_norm=normalize_ja_text(hyp_raw),
        )


def normalize_speaker_vector(
    emb: torch.Tensor,
    *,
    mode: SimilarityMode = "pooled",
) -> np.ndarray:
    """Convert a `(S, D)` speaker embedding to a 1D L2-normalized float32 vector.

    - ``pooled``: mean-pool over token dimension `S` -> `(D,)` before L2-normalizing.
      Captures global speaker timbre; 0.85 cosine threshold is well-calibrated for
      filtering near-center duplicates against existing anchors.
    - ``flat``: flatten `(S, D)` -> `(S * D,)` before L2-normalizing.
    """
    t = emb.detach().cpu().float()
    if mode == "pooled" and t.ndim >= 2:
        vec = t.mean(dim=0).reshape(-1).numpy()
    else:
        vec = t.reshape(-1).numpy()
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def stack_speaker_vectors(
    embeddings: list[torch.Tensor],
    *,
    mode: SimilarityMode = "pooled",
) -> np.ndarray:
    """Stack speaker embeddings into an `(N, D)` L2-normalized float32 matrix."""
    if not embeddings:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([normalize_speaker_vector(e, mode=mode) for e in embeddings], axis=0)


def max_speaker_similarity(
    candidate: torch.Tensor,
    pool_unit_matrix: np.ndarray,
    *,
    mode: SimilarityMode = "pooled",
) -> tuple[float, int | None]:
    """Return `(max_cosine_similarity, best_index)` against `pool_unit_matrix`."""
    if pool_unit_matrix.size == 0:
        return 0.0, None
    cand_vec = normalize_speaker_vector(candidate, mode=mode)
    sims = pool_unit_matrix @ cand_vec
    best_idx = int(np.argmax(sims))
    return float(sims[best_idx]), best_idx


def load_existing_speaker_vectors(
    metadata_paths: list[Path],
    *,
    mode: SimilarityMode = "pooled",
) -> tuple[list[str], np.ndarray]:
    """Load all existing embeddings from `metadata_paths` into `(ids, unit_matrix)`."""
    ids: list[str] = []
    embs: list[torch.Tensor] = []
    for meta_path in metadata_paths:
        if not meta_path.is_file():
            continue
        items = json.loads(meta_path.read_text(encoding="utf-8"))
        for item in items:
            embed_path = Path(item["embed_path"])
            if embed_path.is_file():
                ids.append(str(item["anchor_id"]))
                embs.append(load_speaker_embedding(embed_path))
    return ids, stack_speaker_vectors(embs, mode=mode)
