"""Unit tests for audio QC (signal integrity, CER, and similarity filtering)."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from koepick.audio_qc import (
    check_audio_signal,
    compute_cer,
    max_speaker_similarity,
    normalize_ja_text,
    stack_speaker_vectors,
)


def test_normalize_and_compute_cer() -> None:
    ref = "こんにちは、これは基準音声のサンプルです。"
    hyp_exact = "こんにちはこれは基準音声のサンプルです"
    assert normalize_ja_text(ref) == normalize_ja_text(hyp_exact)
    assert compute_cer(ref, hyp_exact) == 0.0

    # 2 character edits out of 20 normalized chars -> CER = 0.1
    hyp_near = "こんにちはこれは基準音製のサンプルでし"
    cer = compute_cer(ref, hyp_near)
    assert 0.05 <= cer <= 0.15

    assert compute_cer(ref, "") == 1.0


def test_check_audio_signal_valid_silence_and_clipping(tmp_path: Path) -> None:
    sr = 24000
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)

    # Valid speech-like signal
    valid_wav = tmp_path / "valid.wav"
    sf.write(valid_wav, 0.25 * np.sin(2 * np.pi * 220.0 * t), sr)
    res_valid = check_audio_signal(valid_wav)
    assert res_valid.passed is True

    # Near-silence
    silent_wav = tmp_path / "silent.wav"
    sf.write(silent_wav, 0.0001 * np.sin(2 * np.pi * 220.0 * t), sr)
    res_silent = check_audio_signal(silent_wav)
    assert res_silent.passed is False
    assert "near_silence" in res_silent.reason

    # Clipped signal
    clipped_wav = tmp_path / "clipped.wav"
    clipped = np.clip(2.0 * np.sin(2 * np.pi * 220.0 * t), -1.0, 1.0)
    sf.write(clipped_wav, clipped, sr)
    res_clipped = check_audio_signal(clipped_wav)
    assert res_clipped.passed is False
    assert "clipping" in res_clipped.reason


def test_speaker_similarity_pooled_vs_flat() -> None:
    # Two embeddings with identical mean-pooled direction but different token ordering
    e1 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    e2 = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    e_ortho = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])

    mat_pooled = stack_speaker_vectors([e1, e_ortho], mode="pooled")
    sim_pooled, idx_pooled = max_speaker_similarity(e2, mat_pooled, mode="pooled")
    assert idx_pooled == 0
    assert sim_pooled > 0.999

    mat_flat = stack_speaker_vectors([e1, e_ortho], mode="flat")
    sim_flat, _ = max_speaker_similarity(e2, mat_flat, mode="flat")
    assert sim_flat < 0.1
