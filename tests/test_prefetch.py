"""Tests for PrefetchAudioQueue, KoePickSession, and Gradio app wiring."""

import json
from pathlib import Path

import numpy as np
import torch

from koepick.app import KoePickSession, build_gradio_app
from koepick.prefetch import MockSynthesizer, PrefetchAudioQueue
from koepick.tts_engine import load_speaker_embedding
from koepick.vae import SpeakerVAE, SpeakerVAEConfig, save_vae_checkpoint
from koepick.voice_space import VoiceSpace, build_vae_profile_payload


def _make_vae_space(tmp_path: Path, n: int = 12) -> VoiceSpace:
    rng = np.random.default_rng(7)
    torch.manual_seed(7)
    genders = ("female", "male", "neutral")
    ages = ("young", "adult", "mature")
    styles = ("anime", "balanced", "realistic")

    items = [
        {
            "gender": genders[i % len(genders)],
            "age": ages[(i // len(genders)) % len(ages)],
            "style": styles[(i // (len(genders) * len(ages))) % len(styles)],
        }
        for i in range(n)
    ]
    embeddings = [
        torch.from_numpy(rng.normal(0.0, 0.5, size=(16, 64)).astype(np.float32))
        for _ in range(n)
    ]
    cfg = SpeakerVAEConfig(num_tokens=16, token_dim=64, latent_dim=6, hidden_dim=64)
    vae = SpeakerVAE(cfg)
    vae.set_normalization(torch.stack(embeddings, dim=0).reshape(n, -1))
    ckpt = save_vae_checkpoint(vae, tmp_path / "vae.pt")

    payload = build_vae_profile_payload(items, embeddings, vae)
    profile_path = tmp_path / "vae_profile.json"
    profile_path.write_text(json.dumps(payload), encoding="utf-8")
    return VoiceSpace.from_vae_profile(profile_path, vae_ckpt=ckpt)


def test_prefetch_queue_caches_and_deduplicates(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, 12)
    queue = PrefetchAudioQueue(space, MockSynthesizer(duration=0.1), cache_dir=tmp_path / "cache")
    try:
        z = space.coords[0]
        k1, fut1 = queue.submit(z, "テスト")
        k2, fut2 = queue.submit(z, "テスト")
        assert k1 == k2
        assert fut1 is fut2
        wav_path = fut1.result()
        assert wav_path.is_file()
    finally:
        queue.shutdown()


def test_session_end_to_end_and_gradio_build(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, 12)
    queue = PrefetchAudioQueue(space, MockSynthesizer(duration=0.1), cache_dir=tmp_path / "cache")
    try:
        session = KoePickSession(space, queue, export_dir=tmp_path / "exports")
        reps = session.run_onboarding("female", "young", "anime")
        assert len(reps) == 3

        wav_a, wav_b, status = session.pick_initial_and_start(0)
        assert Path(wav_a).is_file()
        assert Path(wav_b).is_file()
        assert "Step 0" in status

        wav_a2, wav_b2, status2 = session.submit_feedback("prefer_b")
        assert Path(wav_a2).is_file()
        assert Path(wav_b2).is_file()
        assert "Step 1" in status2

        _, _, status3 = session.submit_feedback("near_a")
        assert "Step 2" in status3

        _, _, status4 = session.expand_and_next()
        assert "Step 2" in status4

        # History should track initial pick + prefer_b + near_a
        choices = session.history_choices()
        assert len(choices) == 3
        hist_wav, hist_detail = session.inspect_history(choices[-1][1])
        assert hist_wav is not None and Path(hist_wav).is_file()
        assert "VAE連続潜在空間" in hist_detail
        msg = session.select_history_for_export(0)
        assert "確定候補" in msg

        export_path, info = session.export_current_voice("test_voice")
        assert Path(export_path).is_file()
        assert "Saved" in info
        assert "region=" in info
        loaded = load_speaker_embedding(export_path)
        assert loaded.shape == (16, 64)

        styled_wav = session.test_with_caption("こんにちは", "明るく", 1.2)
        assert Path(styled_wav).is_file()

        demo = build_gradio_app(session)
        assert demo is not None
    finally:
        queue.shutdown()


def test_mock_synthesizer_uses_temp_cache_and_cleans_up(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, 12)
    queue = PrefetchAudioQueue(space, MockSynthesizer(duration=0.1))
    temp_dir = queue.cache_dir
    try:
        assert temp_dir != Path("outputs/ui_cache")
        wav_path = queue.get_wav(space.coords[0], "テスト")
        assert wav_path.is_file()
        assert wav_path.parent == temp_dir
    finally:
        queue.shutdown()
    assert not temp_dir.exists()


def test_priority_queue_runs_foreground_before_prefetch(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, 12)
    order: list[str] = []

    class RecordingSynth(MockSynthesizer):
        def synthesize_embedding(self, *, embedding, text, output_wav, caption=None, speaker_kv_scale=None):
            order.append(text)
            return super().synthesize_embedding(
                embedding=embedding,
                text=text,
                output_wav=output_wav,
                caption=caption,
                speaker_kv_scale=speaker_kv_scale,
            )

    queue = PrefetchAudioQueue(space, RecordingSynth(duration=0.05), cache_dir=tmp_path / "cache")
    try:
        queue.prefetch_coords([space.coords[1]], "depth2", priority=2)
        queue.prefetch_coords([space.coords[2]], "depth1", priority=1)
        _, fut = queue.submit(space.coords[3], "foreground", priority=0)
        assert fut.result().is_file()
        assert "foreground" in order
    finally:
        queue.shutdown()


def test_vae_cache_keys_do_not_collide(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, 12)
    queue = PrefetchAudioQueue(space, MockSynthesizer(duration=0.05), cache_dir=tmp_path / "cache")
    try:
        z1 = space.coords[0] + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
        z2 = space.coords[0] + np.array([0.0, 0.05, 0.0, 0.0, 0.0, 0.0])
        k1, f1 = queue.submit(z1, "テスト")
        k2, f2 = queue.submit(z2, "テスト")
        assert k1 != k2
        assert f1.result().is_file()
        assert f2.result().is_file()
    finally:
        queue.shutdown()


def test_speculative_prefetch_hits_in_vae_mode(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, 12)
    queue = PrefetchAudioQueue(space, MockSynthesizer(duration=0.05), cache_dir=tmp_path / "cache")
    try:
        session = KoePickSession(space, queue, export_dir=tmp_path / "exports")
        session.run_onboarding("any", "any", "any")
        session.pick_initial_and_start(0)
        queue._task_queue.join()
        hits_before = queue._cache_hits
        session.submit_feedback("prefer_a")
        assert queue._cache_hits >= hits_before + 2
    finally:
        queue.shutdown()


def test_session_persists_and_restores_across_restarts(tmp_path: Path) -> None:
    space = _make_vae_space(tmp_path, 12)
    state_file = tmp_path / "session_state.json"
    queue1 = PrefetchAudioQueue(space, MockSynthesizer(duration=0.05), cache_dir=tmp_path / "cache")
    try:
        s1 = KoePickSession(space, queue1, export_dir=tmp_path / "exports", state_path=state_file)
        s1.run_onboarding("any", "any", "any")
        s1.pick_initial_and_start(0)
        s1.set_screen("ab_search")
        s1.submit_feedback("prefer_b")
        expected_step = s1.explorer.step
        expected_hist_len = len(s1.history)
        expected_a = s1.cand_a_z.copy()
    finally:
        queue1.shutdown()

    queue2 = PrefetchAudioQueue(space, MockSynthesizer(duration=0.05), cache_dir=tmp_path / "cache")
    try:
        s2 = KoePickSession(space, queue2, export_dir=tmp_path / "exports", state_path=state_file)
        assert s2.current_screen == "ab_search"
        assert s2.explorer.step == expected_step
        assert len(s2.history) == expected_hist_len
        assert s2.cand_a_z is not None and np.allclose(s2.cand_a_z, expected_a)
    finally:
        queue2.shutdown()


def test_cancel_pending_prefetch_drops_stale_speculative_tasks(tmp_path: Path) -> None:
    import threading

    space = _make_vae_space(tmp_path, 12)
    gate = threading.Event()
    started = threading.Event()
    executed: list[str] = []

    class BlockingSynth(MockSynthesizer):
        def synthesize_embedding(self, *, embedding, text, output_wav, caption=None, speaker_kv_scale=None):
            executed.append(text)
            if text == "blocker":
                started.set()
                gate.wait(timeout=2.0)
            return super().synthesize_embedding(
                embedding=embedding,
                text=text,
                output_wav=output_wav,
                caption=caption,
                speaker_kv_scale=speaker_kv_scale,
            )

    queue = PrefetchAudioQueue(space, BlockingSynth(duration=0.05), cache_dir=tmp_path / "cache")
    try:
        _, blocker_fut = queue.submit(space.coords[0], "blocker", priority=0)
        assert started.wait(timeout=2.0)
        k_keep, fut_keep = queue.submit(space.coords[1], "keep", priority=1)
        _, fut_stale = queue.submit(space.coords[2], "stale", priority=1)

        cancelled = queue.cancel_pending_prefetch(keep_keys={k_keep})
        assert cancelled == 1
        assert fut_stale.cancelled()
        assert not fut_keep.cancelled()

        gate.set()
        assert blocker_fut.result().is_file()
        assert fut_keep.result().is_file()
        queue._task_queue.join()
        assert "stale" not in executed
        assert "keep" in executed
    finally:
        gate.set()
        queue.shutdown()
