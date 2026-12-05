"""Analyze WAV files for voice quality, F0, and spectral metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def analyze_wav(path: Path) -> dict[str, float | str]:
    y, sr = sf.read(str(path))
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)

    dur = len(y) / sr
    rms = float(np.sqrt(np.mean(y**2)))
    peak = float(np.max(np.abs(y)))

    # Estimate F0 on voiced frames (50 Hz - 600 Hz) using YIN
    f0 = librosa.yin(y, fmin=50.0, fmax=600.0, sr=sr)
    # Filter out boundary/unvoiced artifacts via energy gating
    frame_rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    min_len = min(len(f0), len(frame_rms))
    f0 = f0[:min_len]
    frame_rms = frame_rms[:min_len]
    voiced = (frame_rms > (rms * 0.25)) & (f0 > 55.0) & (f0 < 550.0)
    voiced_ratio = float(np.mean(voiced)) if len(voiced) > 0 else 0.0
    f0_median = float(np.median(f0[voiced])) if np.any(voiced) else 0.0
    f0_std = float(np.std(f0[voiced])) if np.any(voiced) else 0.0

    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    cent_mean = float(np.mean(cent[frame_rms > (rms * 0.25)])) if np.any(frame_rms > rms * 0.25) else float(np.mean(cent))

    return {
        "file": str(path),
        "dur": dur,
        "rms": rms,
        "peak": peak,
        "voiced_ratio": voiced_ratio,
        "f0_median_hz": f0_median,
        "f0_std_hz": f0_std,
        "spectral_centroid_hz": cent_mean,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze WAV files for duration, RMS, peak, voiced ratio, F0, and spectral centroid."
    )
    parser.add_argument("wavs", nargs="+", help="Paths to WAV files.")
    args = parser.parse_args()

    print(
        f"{'File':<58} {'Dur':>5} {'RMS':>6} {'Peak':>6} "
        f"{'Voiced':>6} {'F0_med':>7} {'F0_std':>7} {'Cent':>7}"
    )
    print("-" * 108)
    for w in args.wavs:
        p = Path(w)
        if not p.is_file():
            print(f"MISSING: {p}")
            continue
        m = analyze_wav(p)
        print(
            f"{p.name:<58} {m['dur']:>5.2f} {m['rms']:>6.4f} {m['peak']:>6.4f} "
            f"{m['voiced_ratio']:>6.2f} {m['f0_median_hz']:>7.1f} {m['f0_std_hz']:>7.1f} "
            f"{m['spectral_centroid_hz']:>7.0f}"
        )


if __name__ == "__main__":
    main()
