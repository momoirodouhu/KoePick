"""Background prefetch queue and cache for low-latency A/B voice comparison."""

from __future__ import annotations

import hashlib
import itertools
import queue
import shutil
import tempfile
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soundfile as sf
import torch

from koepick.tts_engine import KoePickEngine, save_speaker_embedding
from koepick.voice_space import VoiceSpace


class AudioSynthesizer(Protocol):
    """Protocol for synthesizing a WAV file from a `(S, D)` speaker embedding."""

    def synthesize_embedding(
        self,
        *,
        embedding: torch.Tensor,
        text: str,
        output_wav: Path,
        caption: str | None = None,
        speaker_kv_scale: float | None = None,
    ) -> Path: ...


class EngineSynthesizer:
    """Real Irodori-TTS synthesizer backed by `KoePickEngine`."""

    def __init__(
        self,
        engine: KoePickEngine,
        *,
        num_steps: int | None = None,
        seed: int = 1234,
    ) -> None:
        self.engine = engine
        self.num_steps = num_steps
        self.seed = seed

    def synthesize_embedding(
        self,
        *,
        embedding: torch.Tensor,
        text: str,
        output_wav: Path,
        caption: str | None = None,
        speaker_kv_scale: float | None = None,
    ) -> Path:
        embed_path = output_wav.with_suffix(".speaker.safetensors")
        save_speaker_embedding(embedding, embed_path)
        return self.engine.synthesize_from_embed(
            text=text,
            ref_embed_path=embed_path,
            output_wav=output_wav,
            caption=caption,
            speaker_kv_scale=speaker_kv_scale,
            num_steps=self.num_steps,
            seed=self.seed,
        )


class MockSynthesizer:
    """Fast deterministic tone synthesizer for UI/queue testing without GPU."""

    def __init__(self, sample_rate: int = 24000, duration: float = 0.6) -> None:
        self.sample_rate = sample_rate
        self.duration = duration

    def synthesize_embedding(
        self,
        *,
        embedding: torch.Tensor,
        text: str,
        output_wav: Path,
        caption: str | None = None,
        speaker_kv_scale: float | None = None,
    ) -> Path:
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        # Map embedding mean to a distinct audible frequency in [150, 450] Hz
        val = float(torch.tanh(embedding.float().mean()).item())
        freq = 300.0 + 150.0 * val
        t = np.linspace(0.0, self.duration, int(self.sample_rate * self.duration), endpoint=False)
        audio = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        sf.write(str(output_wav), audio, self.sample_rate)
        return output_wav


class PrefetchAudioQueue:
    """Single-worker priority background synthesis queue with edge-quantized disk cache."""

    def __init__(
        self,
        space: VoiceSpace,
        synthesizer: AudioSynthesizer,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.space = space
        self.synthesizer = synthesizer
        self._temp_dir: Path | None = None
        if cache_dir is None:
            if isinstance(synthesizer, MockSynthesizer):
                self._temp_dir = Path(tempfile.mkdtemp(prefix="koepick_mock_"))
                self.cache_dir = self._temp_dir
            else:
                self.cache_dir = Path("outputs/ui_cache")
        else:
            self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._task_queue: queue.PriorityQueue[tuple[int, int, Any]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._futures: dict[str, Future[Path]] = {}
        self._pending_keys: set[str] = set()
        self._speculative_keys: set[str] = set()
        self._in_flight: tuple[int, str] | None = None
        self._completed_count = 0
        self._cache_hits = 0
        self._worker = threading.Thread(
            target=self._worker_loop, name="koepick-prefetch", daemon=True
        )
        self._worker.start()

    @staticmethod
    def _priority_label(priority: int) -> str:
        return {0: "0:FG", 1: "1:1手先", 2: "2:2手先"}.get(priority, f"{priority}")

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                priority, _, item = self._task_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                self._task_queue.task_done()
                break
            key, fut, kwargs = item
            if fut.done():
                with self._lock:
                    self._pending_keys.discard(key)
                    self._speculative_keys.discard(key)
                self._task_queue.task_done()
                continue
            try:
                should_run = fut.set_running_or_notify_cancel()
            except RuntimeError:
                with self._lock:
                    self._pending_keys.discard(key)
                    self._speculative_keys.discard(key)
                self._task_queue.task_done()
                continue
            if should_run:
                with self._lock:
                    self._pending_keys.discard(key)
                    self._speculative_keys.discard(key)
                    self._in_flight = (priority, key)
                    pending_n = len(self._pending_keys)
                t0 = time.perf_counter()
                print(
                    f"[Prefetch] START [{self._priority_label(priority)}] key={key} (待機={pending_n})",
                    flush=True,
                )
                try:
                    result = self.synthesizer.synthesize_embedding(**kwargs)
                except Exception as exc:  # noqa: BLE001
                    fut.set_exception(exc)
                    with self._lock:
                        self._in_flight = None
                    print(f"[Prefetch] FAIL  [{self._priority_label(priority)}] key={key}: {exc}", flush=True)
                else:
                    fut.set_result(result)
                    elapsed = time.perf_counter() - t0
                    with self._lock:
                        self._in_flight = None
                        self._completed_count += 1
                        done_n = self._completed_count
                        pending_n = len(self._pending_keys)
                    print(
                        f"[Prefetch] DONE  [{self._priority_label(priority)}] key={key} "
                        f"({elapsed:.2f}s, 待機={pending_n}, 完了={done_n})",
                        flush=True,
                    )
            self._task_queue.task_done()

    @staticmethod
    def _cache_key(
        emb: torch.Tensor,
        text: str,
        caption: str | None,
        speaker_kv_scale: float | None,
    ) -> str:
        quant = np.round(emb.detach().cpu().float().numpy(), 4)
        h = hashlib.sha1()
        h.update(b"v2|")
        h.update(quant.tobytes())
        kv_str = "" if speaker_kv_scale is None else f"{speaker_kv_scale:.3f}"
        meta = f"|{text}|{caption or ''}|{kv_str}"
        h.update(meta.encode("utf-8"))
        return h.hexdigest()[:16]

    def submit(
        self,
        z: np.ndarray,
        text: str,
        *,
        caption: str | None = None,
        speaker_kv_scale: float | None = None,
        priority: int = 0,
    ) -> tuple[str, Future[Path]]:
        """Schedule synthesis for coordinate `z` (returning cached Future if already queued)."""
        emb, _ = self.space.decode_embedding(z)
        key = self._cache_key(emb, text, caption, speaker_kv_scale)
        wav_path = self.cache_dir / f"{key}.wav"

        with self._lock:
            existing = self._futures.get(key)
            if existing is not None:
                if existing.done():
                    self._cache_hits += 1
                    if priority == 0:
                        print(f"[Prefetch] HIT   [memory] key={key}", flush=True)
                elif priority == 0:
                    kwargs = {
                        "embedding": emb,
                        "text": text,
                        "output_wav": wav_path,
                        "caption": caption,
                        "speaker_kv_scale": speaker_kv_scale,
                    }
                    self._speculative_keys.discard(key)
                    self._pending_keys.add(key)
                    self._task_queue.put((priority, next(self._seq), (key, existing, kwargs)))
                return key, existing

            if wav_path.is_file():
                done_future: Future[Path] = Future()
                done_future.set_result(wav_path)
                self._futures[key] = done_future
                self._cache_hits += 1
                if priority == 0:
                    print(f"[Prefetch] HIT   [disk]   key={key}", flush=True)
                return key, done_future

            fut: Future[Path] = Future()
            self._futures[key] = fut
            kwargs = {
                "embedding": emb,
                "text": text,
                "output_wav": wav_path,
                "caption": caption,
                "speaker_kv_scale": speaker_kv_scale,
            }
            self._pending_keys.add(key)
            if priority > 0:
                self._speculative_keys.add(key)
            self._task_queue.put((priority, next(self._seq), (key, fut, kwargs)))
            return key, fut

    def get_wav(
        self,
        z: np.ndarray,
        text: str,
        *,
        caption: str | None = None,
        speaker_kv_scale: float | None = None,
    ) -> Path:
        """Return the synthesized WAV path for `z`, blocking until ready."""
        _, fut = self.submit(z, text, caption=caption, speaker_kv_scale=speaker_kv_scale)
        return fut.result()

    def prefetch_coords(
        self, coords: list[np.ndarray], text: str, *, priority: int = 1
    ) -> list[str]:
        """Enqueue background synthesis for predicted next candidates."""
        keys: list[str] = []
        for z in coords:
            k, _ = self.submit(z, text, priority=priority)
            keys.append(k)
        return keys

    def cancel_pending_prefetch(self, *, keep_keys: set[str] | None = None) -> int:
        """Cancel queued speculative prefetch tasks that have not started running yet."""
        cancelled = 0
        keep = keep_keys or set()
        with self._lock:
            for key in list(self._speculative_keys):
                if key in keep:
                    continue
                fut = self._futures.get(key)
                if fut is None or fut.done():
                    self._speculative_keys.discard(key)
                    continue
                if fut.cancel():
                    self._futures.pop(key, None)
                    self._pending_keys.discard(key)
                    self._speculative_keys.discard(key)
                    cancelled += 1
        if cancelled > 0:
            print(f"[Prefetch] CANCEL stale={cancelled}", flush=True)
        return cancelled

    def format_status(self) -> str:
        """Return a human-readable summary of live synthesis and prefetch state."""
        with self._lock:
            in_flight = self._in_flight
            pending = len(self._pending_keys)
            completed = self._completed_count
            hits = self._cache_hits
        if in_flight is not None:
            prio, key = in_flight
            state = f"生成中 (`{self._priority_label(prio)}`, `{key[:8]}`)"
        elif pending > 0:
            state = "準備中"
        else:
            state = "待機中（先読み完了）"
        return f"裏側生成: {state} | キュー待ち: {pending}件 | 生成完了: {completed}件 | キャッシュヒット: {hits}件"

    def shutdown(self) -> None:
        self._stop_event.set()
        with self._lock:
            for fut in self._futures.values():
                if not fut.done():
                    fut.cancel()
        self._task_queue.put((-1, next(self._seq), None))
        self._worker.join(timeout=5.0)
        if self._temp_dir is not None and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
