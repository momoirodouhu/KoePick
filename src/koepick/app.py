"""Gradio Web UI and interactive session controller for KoePick."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import numpy as np

from koepick.avatar_ui import (
    DEFAULT_AVATAR_DATA_URI,
    DISCORD_CARD_CSS,
    DISCORD_CARD_JS,
    LOADING_OVERLAY_CSS,
    LOADING_OVERLAY_JS,
    encode_avatar_data_uri,
    render_discord_voice_card,
    render_loading_overlay,
)
from koepick.catalog import DEFAULT_TEST_TEXT
from koepick.explorer import FeedbackType, VoiceExplorer
from koepick.prefetch import PrefetchAudioQueue
from koepick.tts_engine import save_speaker_embedding
from koepick.voice_space import VoiceSpace

_FEEDBACK_LABELS: dict[str, str] = {
    "prefer_a": "A が好き",
    "prefer_b": "B が好き",
    "near_a": "A が惜しい（微調整）",
    "near_b": "B が惜しい（微調整）",
}


@dataclass
class HistoryEntry:
    """One recorded voice selection in the user's exploration history."""

    step: int
    label: str
    z: np.ndarray
    wav_path: str
    detail: str


class KoePickSession:
    """Manages one user's exploration session, prefetching, and export."""

    def __init__(
        self,
        space: VoiceSpace,
        queue: PrefetchAudioQueue,
        *,
        probe_text: str = DEFAULT_TEST_TEXT,
        export_dir: str | Path = "outputs/exported_voices",
        state_path: str | Path | None = None,
    ) -> None:
        self.space = space
        self.queue = queue
        self.probe_text = probe_text
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = (
            Path(state_path) if state_path is not None else self.export_dir.parent / "session_state.json"
        )

        self.explorer = VoiceExplorer(space)
        self.rep_coords: list[np.ndarray] = []
        self.rep_wavs: list[str | None] = [None, None, None]
        self.cand_a_z: np.ndarray | None = None
        self.cand_b_z: np.ndarray | None = None
        self.cand_a_wav: str | None = None
        self.cand_b_wav: str | None = None
        self.test_wav: str | None = None
        self.mode_tag: str = "global"
        self.current_screen: str = "onboarding"
        self.last_status: str = "探索を開始すると詳細が表示されます。"
        self.history: list[HistoryEntry] = []
        self.load_state()

    def _space_signature(self) -> dict[str, int]:
        return {
            "num_regions": len(self.space.region_labels),
            "latent_dim": self.space.latent_dim,
        }

    def save_state(self) -> None:
        """Persist session & explorer progress to disk for reload/restart recovery."""
        payload = {
            "space_signature": self._space_signature(),
            "current_screen": self.current_screen,
            "rep_coords": [c.tolist() for c in self.rep_coords],
            "rep_wavs": self.rep_wavs,
            "cand_a_z": self.cand_a_z.tolist() if self.cand_a_z is not None else None,
            "cand_b_z": self.cand_b_z.tolist() if self.cand_b_z is not None else None,
            "cand_a_wav": self.cand_a_wav,
            "cand_b_wav": self.cand_b_wav,
            "test_wav": self.test_wav,
            "mode_tag": self.mode_tag,
            "last_status": self.last_status,
            "explorer": {
                "step": self.explorer.step,
                "incumbent_z": self.explorer.incumbent_z.tolist(),
                "observed_z": [z.tolist() for z in self.explorer.observed_z],
                "comparisons": [[int(w), int(l_idx)] for w, l_idx in self.explorer.comparisons],
                "negative_z": [z.tolist() for z in self.explorer.negative_z],
                "momentum_dir": (
                    self.explorer.momentum_dir.tolist()
                    if self.explorer.momentum_dir is not None
                    else None
                ),
                "search_radius": float(self.explorer.search_radius),
                "spread_boost": float(self.explorer.spread_boost),
                "onboarding_filter": list(self.explorer.onboarding_filter),
            },
            "history": [
                {
                    "step": h.step,
                    "label": h.label,
                    "z": h.z.tolist(),
                    "wav_path": h.wav_path,
                    "detail": h.detail,
                }
                for h in self.history
            ],
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.state_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self.state_path)
        except OSError:
            pass

    def load_state(self) -> bool:
        """Restore saved session progress from disk if compatible with the active VoiceSpace."""
        if not self.state_path.is_file():
            return False
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False

        if payload.get("space_signature") != self._space_signature():
            return False

        try:
            ex_data = payload["explorer"]
            ex = VoiceExplorer(self.space)
            ex.step = int(ex_data["step"])
            ex.incumbent_z = np.asarray(ex_data["incumbent_z"], dtype=np.float64)
            ex.observed_z = [np.asarray(z, dtype=np.float64) for z in ex_data["observed_z"]]
            ex.comparisons = [(int(w), int(l_idx)) for w, l_idx in ex_data["comparisons"]]
            ex.negative_z = [np.asarray(z, dtype=np.float64) for z in ex_data["negative_z"]]
            m_dir = ex_data.get("momentum_dir")
            ex.momentum_dir = np.asarray(m_dir, dtype=np.float64) if m_dir is not None else None
            if "search_radius" in ex_data:
                ex.search_radius = float(ex_data["search_radius"])
            ex.spread_boost = float(ex_data.get("spread_boost", 0.0))
            ob = ex_data.get("onboarding_filter")
            if isinstance(ob, list) and len(ob) == 3:
                ex.onboarding_filter = (ob[0], ob[1], ob[2])

            self.explorer = ex
            self.current_screen = str(payload.get("current_screen", "onboarding"))
            self.rep_coords = [
                np.asarray(c, dtype=np.float64) for c in payload.get("rep_coords", [])
            ]
            self.rep_wavs = list(payload.get("rep_wavs", [None, None, None]))
            a_z = payload.get("cand_a_z")
            b_z = payload.get("cand_b_z")
            self.cand_a_z = np.asarray(a_z, dtype=np.float64) if a_z is not None else None
            self.cand_b_z = np.asarray(b_z, dtype=np.float64) if b_z is not None else None
            a_wav = payload.get("cand_a_wav")
            b_wav = payload.get("cand_b_wav")
            self.cand_a_wav = a_wav if (a_wav and Path(a_wav).is_file()) else None
            self.cand_b_wav = b_wav if (b_wav and Path(b_wav).is_file()) else None
            t_wav = payload.get("test_wav")
            self.test_wav = t_wav if (t_wav and Path(t_wav).is_file()) else None
            self.mode_tag = str(payload.get("mode_tag", "global"))
            self.last_status = str(payload.get("last_status", "探索を開始すると詳細が表示されます。"))
            self.history = [
                HistoryEntry(
                    step=int(h["step"]),
                    label=str(h["label"]),
                    z=np.asarray(h["z"], dtype=np.float64),
                    wav_path=str(h["wav_path"]),
                    detail=str(h["detail"]),
                )
                for h in payload.get("history", [])
            ]
            return True
        except (KeyError, TypeError, ValueError):
            return False

    def set_screen(self, screen: str) -> None:
        if screen != "setup" and screen != self.current_screen:
            self.current_screen = screen
            self.save_state()

    def _describe_coord(self, z: np.ndarray, *, header: str) -> str:
        """Format human-readable voice space details for latent coordinate `z`."""
        _, nearest_region = self.space.decode_embedding(z)
        z_norm = float(np.linalg.norm(z))
        return (
            f"**{header}**\n"
            f"- 空間: VAE連続潜在空間 (`dim={self.space.latent_dim}`, `|z|={z_norm:.2f}`)\n"
            f"- 近傍スタイル領域: `{nearest_region}`"
        )

    def _record_history_entry(
        self,
        *,
        step: int,
        label: str,
        z: np.ndarray,
        wav_path: str,
        mode: str,
    ) -> None:
        detail = self._describe_coord(z, header=label) + f"\n- Step: {step} | Mode: {mode}"
        self.history.append(
            HistoryEntry(
                step=step,
                label=label,
                z=z.copy(),
                wav_path=wav_path,
                detail=detail,
            )
        )

    def run_onboarding(
        self,
        gender: str,
        age: str,
        style: str,
    ) -> list[np.ndarray]:
        """Step 1: filter/sample by 3 questions and return up to 3 starting coordinates."""
        self.explorer = VoiceExplorer(self.space)
        self.history = []
        self.cand_a_z = None
        self.cand_b_z = None
        self.cand_a_wav = None
        self.cand_b_wav = None
        self.rep_wavs = [None, None, None]
        g = None if gender == "any" else gender
        a = None if age == "any" else age
        s = None if style == "any" else style
        self.rep_coords = self.explorer.start_from_onboarding_coords(gender=g, age=a, style=s, count=3)
        self.save_state()
        return list(self.rep_coords)

    def pick_initial_and_start(self, pick_slot: int) -> tuple[str, str, str]:
        """Select one of the representative voices and render the first A/B pair."""
        if not self.rep_coords:
            self.rep_coords = self.space.sample_region_coords(count=3)

        slot = min(pick_slot, len(self.rep_coords) - 1)
        coord = self.rep_coords[slot]
        self.explorer.select_initial_coord(coord)
        self.history = []
        init_wav = str(self.queue.get_wav(self.explorer.incumbent_z, self.probe_text))
        label_suffix = f"候補 {slot + 1}"
        self._record_history_entry(
            step=0,
            label=f"Step 0: 初期選択 ({label_suffix})",
            z=self.explorer.incumbent_z,
            wav_path=init_wav,
            mode="onboarding",
        )
        return self._prepare_next_pair()

    def _prefetch_likely_next(self) -> None:
        """Speculatively queue likely next A/B candidates up to 2 steps ahead."""
        if self.cand_a_z is None or self.cand_b_z is None:
            return
        depth1_coords: list[np.ndarray] = []
        depth2_coords: list[np.ndarray] = []

        for fb in ("prefer_a", "prefer_b", "neither"):
            sim1 = copy.deepcopy(self.explorer)
            sim1.record_feedback(self.cand_a_z, self.cand_b_z, fb)
            next_a, next_b, _ = sim1.next_ab_pair()
            depth1_coords.extend([next_a, next_b])

            if fb in ("prefer_a", "prefer_b"):
                for fb2 in ("prefer_a", "prefer_b"):
                    sim2 = copy.deepcopy(sim1)
                    sim2.record_feedback(next_a, next_b, fb2)
                    n2_a, n2_b, _ = sim2.next_ab_pair()
                    depth2_coords.extend([n2_a, n2_b])

        self.queue.prefetch_coords(depth1_coords, self.probe_text, priority=1)
        self.queue.prefetch_coords(depth2_coords, self.probe_text, priority=2)

    def _prepare_next_pair(self) -> tuple[str, str, str]:
        self.cand_a_z, self.cand_b_z, self.mode_tag = self.explorer.next_ab_pair()
        # Submit both A and B immediately, cancel stale speculative tasks, then wait for both
        key_a, fut_a = self.queue.submit(self.cand_a_z, self.probe_text)
        key_b, fut_b = self.queue.submit(self.cand_b_z, self.probe_text)
        self.queue.cancel_pending_prefetch(keep_keys={key_a, key_b})
        wav_a = str(fut_a.result())
        wav_b = str(fut_b.result())
        self.cand_a_wav = wav_a
        self.cand_b_wav = wav_b
        # Speculatively prefetch next candidates in background while user listens
        self._prefetch_likely_next()
        status = (
            f"Step {self.explorer.step} | Mode: {self.mode_tag} | "
            f"Negatives: {len(self.explorer.negative_z)} | "
            f"History: {len(self.history)}"
        )
        self.last_status = status
        self.save_state()
        return wav_a, wav_b, status

    def submit_feedback(self, feedback: FeedbackType) -> tuple[str, str, str]:
        """Record A/B/惜しい/違う feedback and return the next A/B pair."""
        if self.cand_a_z is None or self.cand_b_z is None:
            return self.pick_initial_and_start(0)
        step_num = self.explorer.step + 1
        prev_mode = self.mode_tag
        self.explorer.record_feedback(self.cand_a_z, self.cand_b_z, feedback)

        if feedback in _FEEDBACK_LABELS:
            if feedback == "prefer_a" and self.cand_a_wav is not None:
                hist_wav = self.cand_a_wav
            elif feedback == "prefer_b" and self.cand_b_wav is not None:
                hist_wav = self.cand_b_wav
            else:
                hist_wav = str(self.queue.get_wav(self.explorer.incumbent_z, self.probe_text))
            self._record_history_entry(
                step=step_num,
                label=f"Step {step_num}: {_FEEDBACK_LABELS[feedback]}",
                z=self.explorer.incumbent_z,
                wav_path=hist_wav,
                mode=prev_mode,
            )

        return self._prepare_next_pair()

    def expand_and_next(self) -> tuple[str, str, str]:
        """Widen search radius ('方向性を広げる') and return the next A/B pair."""
        self.explorer.expand_search()
        return self._prepare_next_pair()

    def history_choices(self) -> list[tuple[str, int]]:
        """Return dropdown choices `(label, index)` ordered from newest to oldest."""
        return [(entry.label, idx) for idx, entry in reversed(list(enumerate(self.history)))]

    def inspect_history(self, idx: int | None) -> tuple[str | None, str]:
        """Return `(wav_path, detail_markdown)` for the selected history index."""
        if idx is None or not (0 <= idx < len(self.history)):
            return None, "履歴を選択すると、ここに音声の詳細が表示されます。"
        entry = self.history[idx]
        return entry.wav_path, entry.detail

    def restore_from_history(self, idx: int | None) -> tuple[str, str, str]:
        """Set a historical voice as the current base and propose a fresh A/B pair."""
        if idx is None or not (0 <= idx < len(self.history)):
            return self._prepare_next_pair()
        entry = self.history[idx]
        self.explorer.incumbent_z = entry.z.copy()
        self.explorer.spread_boost = 0.0
        return self._prepare_next_pair()

    def select_history_for_export(self, idx: int | None) -> str:
        """Set a historical voice as the incumbent voice for export/testing."""
        if idx is None or not (0 <= idx < len(self.history)):
            return "履歴が選択されていません。"
        entry = self.history[idx]
        self.explorer.incumbent_z = entry.z.copy()
        self.save_state()
        return f"確定候補を **{entry.label}** に設定しました（テスト・保存できます）。"

    def finalize_candidate(self, side: str) -> str:
        """Finalize candidate A or B as the current incumbent for testing and export."""
        target_z = self.cand_a_z if side == "a" else self.cand_b_z
        target_wav = self.cand_a_wav if side == "a" else self.cand_b_wav
        label_name = "音声 A" if side == "a" else "音声 B"
        if target_z is None:
            return "現在の探索候補でテスト・保存できます。"
        self.explorer.incumbent_z = target_z.copy()
        wav = target_wav or str(self.queue.get_wav(target_z, self.probe_text))
        self._record_history_entry(
            step=self.explorer.step,
            label=f"確定: {label_name} (Step {self.explorer.step})",
            z=target_z,
            wav_path=wav,
            mode=self.mode_tag,
        )
        self.save_state()
        return f"**{label_name}** を確定候補に設定しました（テスト・保存できます）。"

    def export_current_voice(self, voice_name: str = "my_voice") -> tuple[str, str]:
        """Export current incumbent voice to `.speaker.safetensors`."""
        safe_name = "".join(c for c in voice_name if c.isalnum() or c in ("-", "_")) or "my_voice"
        emb, region = self.space.decode_embedding(self.explorer.incumbent_z)
        out_path = self.export_dir / f"{safe_name}.speaker.safetensors"
        save_speaker_embedding(emb, out_path)
        z_norm = float(np.linalg.norm(self.explorer.incumbent_z))
        info = f"Saved {out_path} (shape={tuple(emb.shape)}, |z|={z_norm:.2f}, region={region})"
        return str(out_path), info

    def test_with_caption(
        self,
        text: str,
        caption: str,
        speaker_kv_scale: float | None = None,
    ) -> str:
        """Synthesize a custom line + emotion caption using the current incumbent voice."""
        resolved_kv = (
            None
            if (speaker_kv_scale is None or abs(float(speaker_kv_scale) - 1.0) < 1e-6)
            else float(speaker_kv_scale)
        )
        wav_path = self.queue.get_wav(
            self.explorer.incumbent_z,
            text=text.strip() or self.probe_text,
            caption=caption.strip() or None,
            speaker_kv_scale=resolved_kv,
        )
        self.test_wav = str(wav_path)
        self.save_state()
        return str(wav_path)


def _make_discord_card(slot_id: str, title: str) -> gr.HTML:
    """Create a Gradio HTML component preloaded with Discord-style card CSS/JS."""
    return gr.HTML(
        value=render_discord_voice_card(slot_id, title),
        css_template=DISCORD_CARD_CSS,
        js_on_load=DISCORD_CARD_JS,
    )


_SCREEN_TITLES: dict[str, str] = {
    "onboarding": "1. 入り口の3問",
    "pick_initial": "2. 初期候補を選ぶ",
    "ab_search": "3. A/B 比較探索",
    "history": "4. 探索履歴・詳細",
    "test_export": "5. 演技テスト・保存",
    "setup": "キャラ・再生設定",
}


def build_gradio_app(session: KoePickSession) -> gr.Blocks:
    """Create the KoePick Gradio Blocks application with separated mobile-friendly screens."""
    with gr.Blocks(title="KoePick - Voice Exploration") as demo:
        gr.HTML(
            value=render_loading_overlay(),
            css_template=LOADING_OVERLAY_CSS,
            js_on_load=LOADING_OVERLAY_JS,
        )
        avatar_uri_box = gr.Textbox(value=DEFAULT_AVATAR_DATA_URI, visible=False)
        rep_wavs_state = gr.State([None, None, None])
        test_wav_state = gr.State(None)
        current_screen_state = gr.State("onboarding")
        prev_screen_state = gr.State("onboarding")

        with gr.Row():
            header_md = gr.Markdown(f"### KoePick | {_SCREEN_TITLES['onboarding']}")
            open_setup_btn = gr.Button("⚙️ キャラ・倍速設定", size="sm")

        # --- Screen 1: Onboarding (3 questions) ---
        with gr.Column(visible=True) as screen_onboarding:
            gr.Markdown("理想の声に近い条件を3つ選んでください。")
            gender_radio = gr.Radio(
                choices=[("女性", "female"), ("男性", "male"), ("中性的", "neutral"), ("指定なし", "any")],
                value="female",
                label="性別",
            )
            age_radio = gr.Radio(
                choices=[("若い", "young"), ("大人", "adult"), ("年配", "mature"), ("指定なし", "any")],
                value="young",
                label="年齢感",
            )
            style_radio = gr.Radio(
                choices=[("アニメ寄り", "anime"), ("中間", "balanced"), ("リアル寄り", "realistic"), ("指定なし", "any")],
                value="anime",
                label="質感",
            )
            find_reps_btn = gr.Button("代表3パターンを聴く →", variant="primary", size="lg")

        # --- Screen 2: Pick initial anchor ---
        with gr.Column(visible=False) as screen_pick_initial:
            with gr.Row():
                back_to_onboarding_btn = gr.Button("← 条件を選び直す", size="sm")
            gr.Markdown("一番イメージに近い声を1つ選ぶと、A/B 比較が始まります。")
            with gr.Row():
                with gr.Column():
                    rep_card_0 = _make_discord_card("rep_0", "候補 1")
                    pick_btn_0 = gr.Button("候補 1 に近い（探索開始） →", variant="primary")
                with gr.Column():
                    rep_card_1 = _make_discord_card("rep_1", "候補 2")
                    pick_btn_1 = gr.Button("候補 2 に近い（探索開始） →", variant="primary")
                with gr.Column():
                    rep_card_2 = _make_discord_card("rep_2", "候補 3")
                    pick_btn_2 = gr.Button("候補 3 に近い（探索開始） →", variant="primary")

        # --- Screen 3: A/B comparison (focused) ---
        with gr.Column(visible=False) as screen_ab_search:
            with gr.Row():
                ab_step_md = gr.Markdown("**探索 Step 0**")
                open_history_btn = gr.Button("📜 履歴", size="sm")

            with gr.Row():
                card_a = _make_discord_card("ab_a", "音声 A")
                card_b = _make_discord_card("ab_b", "音声 B")

            with gr.Row():
                btn_pref_a = gr.Button("A が好き", variant="primary")
                btn_pref_b = gr.Button("B が好き", variant="primary")
            with gr.Row():
                btn_near_a = gr.Button("A が惜しい（微調整）")
                btn_near_b = gr.Button("B が惜しい（微調整）")
            with gr.Row():
                btn_neither = gr.Button("どちらも違う")
                btn_expand = gr.Button("方向性を広げる")
            with gr.Row():
                btn_decide_a = gr.Button("音声 A で決定 →", variant="secondary")
                btn_decide_b = gr.Button("音声 B で決定 →", variant="secondary")

            with gr.Accordion("詳細ステータス（開発用）", open=False):
                status_md = gr.Markdown("探索を開始すると詳細が表示されます。")
                queue_status_md = gr.Markdown(session.queue.format_status())
                status_timer = gr.Timer(value=2.0)

        # --- Screen 4: History & details ---
        with gr.Column(visible=False) as screen_history:
            with gr.Row():
                back_to_ab_btn = gr.Button("← A/B 比較に戻る", size="sm")
            history_dd = gr.Dropdown(
                choices=[],
                value=None,
                label="これまで選んだ声",
                interactive=True,
            )
            history_audio = gr.Audio(label="履歴音声の再試聴", type="filepath")
            history_detail = gr.Markdown("履歴を選択すると、ここに音声の詳細が表示されます。")
            with gr.Row():
                history_resume_btn = gr.Button("この声の周辺から探索再開 →")
                history_export_btn = gr.Button("この声で決定 →", variant="primary")

        # --- Screen 5: Acting test & export ---
        with gr.Column(visible=False) as screen_test_export:
            with gr.Row():
                test_back_to_ab_btn = gr.Button("← A/B 比較に戻る", size="sm")
                test_to_history_btn = gr.Button("📜 履歴から選ぶ", size="sm")

            gr.Markdown("### 演技・感情テスト")
            test_text_tb = gr.Textbox(value=session.probe_text, label="セリフ")
            test_caption_tb = gr.Textbox(
                value="嬉しそうに、少し弾んだ明るい声で",
                label="スタイル / 感情キャプション",
            )
            with gr.Accordion("詳細パラメータ", open=False):
                kv_scale_slider = gr.Slider(
                    minimum=0.8,
                    maximum=1.8,
                    step=0.1,
                    value=1.0,
                    label="speaker_kv_scale（声の固定度・1.0で探索時と同じ）",
                )
            test_btn = gr.Button("この声でセリフを生成", variant="primary")
            test_card = _make_discord_card("test", "生成結果")

            gr.Markdown("### ボイスを保存")
            with gr.Row():
                voice_name_tb = gr.Textbox(value="koepick_voice", label="ボイス名")
                export_btn = gr.Button(".speaker.safetensors を保存", variant="primary")
            export_info = gr.Markdown("")
            export_file = gr.File(label="保存ファイル")

        # --- Screen 0: Character & playback setup ---
        with gr.Column(visible=False) as screen_setup:
            with gr.Row():
                close_setup_btn = gr.Button("← 戻る", variant="primary", size="sm")
                reset_avatar_btn = gr.Button("デフォルト画像に戻す", size="sm")
            with gr.Row():
                with gr.Column(scale=1):
                    setup_preview_card = _make_discord_card("setup_preview", "プレビュー")
                with gr.Column(scale=2):
                    avatar_img_input = gr.Image(
                        label="キャラアイコン / 立ち絵（ドラッグ＆ドロップ・貼り付け可）",
                        type="filepath",
                        sources=["upload", "clipboard"],
                        height=160,
                    )
                    char_name_tb = gr.Textbox(
                        value="",
                        label="キャラ名（任意）",
                        placeholder="例: アイリス",
                    )
            playback_rate_radio = gr.Radio(
                choices=[("0.8x", 0.8), ("1.0x", 1.0), ("1.25x", 1.25), ("1.5x", 1.5), ("2.0x", 2.0)],
                value=1.0,
                label="再生速度（全音声で固定）",
            )

        screen_outputs = [
            screen_onboarding,
            screen_pick_initial,
            screen_ab_search,
            screen_history,
            screen_test_export,
            screen_setup,
            header_md,
            current_screen_state,
            open_setup_btn,
        ]
        _screen_order = (
            "onboarding",
            "pick_initial",
            "ab_search",
            "history",
            "test_export",
            "setup",
        )

        def _nav(target: str):
            session.set_screen(target)
            vis = [gr.Column(visible=(name == target)) for name in _screen_order]
            title = f"### KoePick | {_SCREEN_TITLES.get(target, target)}"
            setup_btn_vis = gr.Button(visible=(target != "setup"))
            return (*vis, title, target, setup_btn_vis)

        def _open_setup(current_screen: str):
            return (*_nav("setup"), current_screen)

        def _close_setup(prev_screen: str):
            target = prev_screen if prev_screen in _screen_order and prev_screen != "setup" else "onboarding"
            return _nav(target)

        open_setup_btn.click(
            _open_setup,
            inputs=[current_screen_state],
            outputs=[*screen_outputs, prev_screen_state],
            show_progress="hidden",
        )
        close_setup_btn.click(
            _close_setup,
            inputs=[prev_screen_state],
            outputs=screen_outputs,
            show_progress="hidden",
        )
        back_to_onboarding_btn.click(
            lambda: _nav("onboarding"),
            outputs=screen_outputs,
            show_progress="hidden",
        )
        open_history_btn.click(
            lambda: _nav("history"),
            outputs=screen_outputs,
            show_progress="hidden",
        )
        back_to_ab_btn.click(
            lambda: _nav("ab_search"),
            outputs=screen_outputs,
            show_progress="hidden",
        )
        test_back_to_ab_btn.click(
            lambda: _nav("ab_search"),
            outputs=screen_outputs,
            show_progress="hidden",
        )
        test_to_history_btn.click(
            lambda: _nav("history"),
            outputs=screen_outputs,
            show_progress="hidden",
        )

        def _render_ab_cards(
            avatar_uri: str,
            char_name: str,
            wav_a: str | None,
            wav_b: str | None,
        ) -> tuple[str, str]:
            return (
                render_discord_voice_card(
                    "ab_a",
                    "音声 A",
                    avatar_uri=avatar_uri,
                    wav_path=wav_a,
                    character_name=char_name,
                ),
                render_discord_voice_card(
                    "ab_b",
                    "音声 B",
                    avatar_uri=avatar_uri,
                    wav_path=wav_b,
                    character_name=char_name,
                ),
            )

        def _render_rep_cards(
            avatar_uri: str,
            char_name: str,
            rep_wavs: list[str | None],
        ) -> tuple[str, str, str]:
            padded = list(rep_wavs) + [None] * (3 - len(rep_wavs))
            return tuple(
                render_discord_voice_card(
                    f"rep_{i}",
                    f"候補 {i + 1}",
                    avatar_uri=avatar_uri,
                    wav_path=padded[i],
                    character_name=char_name,
                )
                for i in range(3)
            )

        def _render_all_cards(
            avatar_uri: str,
            char_name: str,
            rep_wavs: list[str | None],
            test_wav: str | None,
        ):
            resolved_uri = avatar_uri or DEFAULT_AVATAR_DATA_URI
            r0, r1, r2 = _render_rep_cards(resolved_uri, char_name, rep_wavs or [None, None, None])
            ca, cb = _render_ab_cards(resolved_uri, char_name, session.cand_a_wav, session.cand_b_wav)
            tc = render_discord_voice_card(
                "test",
                "生成結果",
                avatar_uri=resolved_uri,
                wav_path=test_wav,
                character_name=char_name,
            )
            sp = render_discord_voice_card(
                "setup_preview",
                "プレビュー",
                avatar_uri=resolved_uri,
                character_name=char_name,
            )
            return r0, r1, r2, ca, cb, tc, sp

        def _on_avatar_upload(
            img_path: str | None,
            char_name: str,
            rep_wavs: list[str | None],
            test_wav: str | None,
        ):
            avatar_uri = encode_avatar_data_uri(img_path, max_size=384)
            return avatar_uri, *_render_all_cards(avatar_uri, char_name, rep_wavs, test_wav)

        def _on_reset_avatar(
            char_name: str,
            rep_wavs: list[str | None],
            test_wav: str | None,
        ):
            return None, DEFAULT_AVATAR_DATA_URI, *_render_all_cards(
                DEFAULT_AVATAR_DATA_URI,
                char_name,
                rep_wavs,
                test_wav,
            )

        card_preview_outputs = [
            rep_card_0,
            rep_card_1,
            rep_card_2,
            card_a,
            card_b,
            test_card,
            setup_preview_card,
        ]
        save_profile_js = (
            "(uri, name) => { try { "
            "if (uri) { localStorage.setItem('koepick_avatar_uri', uri); } "
            "localStorage.setItem('koepick_char_name', name || ''); "
            "} catch (_) {} }"
        )
        load_profile_js = (
            "(rate, defaultUri, name) => { try { "
            "const r = parseFloat(localStorage.getItem('koepick_playback_rate')); "
            "const savedRate = [0.8, 1.0, 1.25, 1.5, 2.0].includes(r) ? r : rate; "
            "const uri = localStorage.getItem('koepick_avatar_uri') || defaultUri; "
            "const savedName = localStorage.getItem('koepick_char_name') || name || ''; "
            "return [savedRate, uri, savedName]; "
            "} catch (_) { return [rate, defaultUri, name || '']; } }"
        )

        avatar_img_input.change(
            _on_avatar_upload,
            inputs=[avatar_img_input, char_name_tb, rep_wavs_state, test_wav_state],
            outputs=[avatar_uri_box, *card_preview_outputs],
            show_progress="hidden",
        ).then(
            fn=lambda *_args: None,
            inputs=[avatar_uri_box, char_name_tb],
            js=save_profile_js,
            queue=False,
            show_progress="hidden",
        )
        char_name_tb.change(
            _render_all_cards,
            inputs=[avatar_uri_box, char_name_tb, rep_wavs_state, test_wav_state],
            outputs=card_preview_outputs,
            show_progress="hidden",
        ).then(
            fn=lambda *_args: None,
            inputs=[avatar_uri_box, char_name_tb],
            js=save_profile_js,
            queue=False,
            show_progress="hidden",
        )
        reset_avatar_btn.click(
            _on_reset_avatar,
            inputs=[char_name_tb, rep_wavs_state, test_wav_state],
            outputs=[avatar_img_input, avatar_uri_box, *card_preview_outputs],
            show_progress="hidden",
        ).then(
            fn=lambda *_args: None,
            inputs=[avatar_uri_box, char_name_tb],
            js=save_profile_js,
            queue=False,
            show_progress="hidden",
        )

        playback_rate_radio.change(
            fn=lambda *_args: None,
            inputs=[playback_rate_radio],
            js="(rate) => { if (window.__koepickSetPlaybackRate) { window.__koepickSetPlaybackRate(rate); } }",
            queue=False,
            show_progress="hidden",
        )
        def _restore_session_ui(avatar_uri: str, char_name: str):
            if session.cand_a_wav is None and session.cand_a_z is not None:
                session.cand_a_wav = str(session.queue.get_wav(session.cand_a_z, session.probe_text))
            if session.cand_b_wav is None and session.cand_b_z is not None:
                session.cand_b_wav = str(session.queue.get_wav(session.cand_b_z, session.probe_text))
            cards = _render_all_cards(avatar_uri, char_name, session.rep_wavs, session.test_wav)
            choices = session.history_choices()
            latest_idx = choices[0][1] if choices else None
            hist_wav, hist_detail = session.inspect_history(latest_idx)
            step_label = f"**探索 Step {session.explorer.step}**"
            target = (
                session.current_screen
                if session.current_screen in _screen_order and session.current_screen != "setup"
                else "onboarding"
            )
            return (
                session.rep_wavs,
                session.test_wav,
                *cards,
                step_label,
                session.last_status,
                gr.Dropdown(choices=choices, value=latest_idx),
                hist_wav,
                hist_detail,
                *_nav(target),
            )

        demo.load(
            fn=lambda r, u, n: (r, u, n),
            inputs=[playback_rate_radio, avatar_uri_box, char_name_tb],
            outputs=[playback_rate_radio, avatar_uri_box, char_name_tb],
            js=load_profile_js,
            queue=False,
            show_progress="hidden",
        ).then(
            _restore_session_ui,
            inputs=[avatar_uri_box, char_name_tb],
            outputs=[
                rep_wavs_state,
                test_wav_state,
                *card_preview_outputs,
                ab_step_md,
                status_md,
                history_dd,
                history_audio,
                history_detail,
                *screen_outputs,
            ],
            show_progress="hidden",
        )

        def _on_find_reps(g: str, a: str, s: str, avatar_uri: str, char_name: str):
            rep_coords = session.run_onboarding(g, a, s)
            paths: list[str | None] = [None, None, None]
            pending: list[tuple[int, object]] = []
            for i in range(min(3, len(rep_coords))):
                _, fut = session.queue.submit(rep_coords[i], session.probe_text)
                pending.append((i, fut))
            for i, fut in pending:
                paths[i] = str(fut.result())
            session.rep_wavs = paths
            session.save_state()
            r0, r1, r2 = _render_rep_cards(avatar_uri, char_name, paths)
            return r0, r1, r2, paths, *_nav("pick_initial")

        def _bind_with_loading(
            btn: gr.Button,
            fn,
            *,
            inputs: list | None = None,
            outputs: list | None = None,
            title: str,
            subtitle: str = "キャラクターに合う声を探しています",
        ) -> None:
            safe_title = title.replace("'", "\\'")
            safe_sub = subtitle.replace("'", "\\'")
            if inputs:
                arg_names = ", ".join(f"a{i}" for i in range(len(inputs)))
                show_js = (
                    f"({arg_names}) => {{ "
                    f"if (window.__koepickShowLoading) window.__koepickShowLoading('{safe_title}', '{safe_sub}'); "
                    f"return [{arg_names}]; }}"
                )
            else:
                show_js = (
                    f"() => {{ "
                    f"if (window.__koepickShowLoading) window.__koepickShowLoading('{safe_title}', '{safe_sub}'); "
                    f"}}"
                )
            btn.click(
                fn,
                inputs=inputs,
                outputs=outputs,
                js=show_js,
                show_progress="hidden",
            ).then(
                fn=lambda: None,
                js="() => { if (window.__koepickHideLoading) window.__koepickHideLoading(); }",
                queue=False,
                show_progress="hidden",
            )

        _bind_with_loading(
            find_reps_btn,
            _on_find_reps,
            inputs=[gender_radio, age_radio, style_radio, avatar_uri_box, char_name_tb],
            outputs=[
                rep_card_0,
                rep_card_1,
                rep_card_2,
                rep_wavs_state,
                *screen_outputs,
            ],
            title="代表ボイスを準備中...",
            subtitle="条件に合う3パターンを選んでいます",
        )

        def _history_ui_state():
            choices = session.history_choices()
            latest_idx = choices[0][1] if choices else None
            hist_wav, hist_detail = session.inspect_history(latest_idx)
            return gr.Dropdown(choices=choices, value=latest_idx), hist_wav, hist_detail

        def _ab_return_bundle(
            wav_a: str,
            wav_b: str,
            status: str,
            avatar_uri: str,
            char_name: str,
        ):
            ca, cb = _render_ab_cards(avatar_uri, char_name, wav_a, wav_b)
            dd, hist_wav, hist_detail = _history_ui_state()
            step_label = f"**探索 Step {session.explorer.step}**"
            return ca, cb, step_label, status, dd, hist_wav, hist_detail

        def _start_from_slot(slot: int, avatar_uri: str, char_name: str):
            wav_a, wav_b, status = session.pick_initial_and_start(slot)
            return (*_ab_return_bundle(wav_a, wav_b, status, avatar_uri, char_name), *_nav("ab_search"))

        def _on_feedback(fb: FeedbackType, avatar_uri: str, char_name: str):
            wav_a, wav_b, status = session.submit_feedback(fb)
            return _ab_return_bundle(wav_a, wav_b, status, avatar_uri, char_name)

        def _on_expand(avatar_uri: str, char_name: str):
            wav_a, wav_b, status = session.expand_and_next()
            return _ab_return_bundle(wav_a, wav_b, status, avatar_uri, char_name)

        def _on_resume_from_history(idx: int | None, avatar_uri: str, char_name: str):
            wav_a, wav_b, status = session.restore_from_history(idx)
            return (*_ab_return_bundle(wav_a, wav_b, status, avatar_uri, char_name), *_nav("ab_search"))

        def _on_select_for_export(idx: int | None):
            msg = session.select_history_for_export(idx)
            return msg, *_nav("test_export")

        ab_with_history_outputs = [
            card_a,
            card_b,
            ab_step_md,
            status_md,
            history_dd,
            history_audio,
            history_detail,
        ]

        for slot, btn in enumerate((pick_btn_0, pick_btn_1, pick_btn_2)):
            _bind_with_loading(
                btn,
                lambda au, cn, s=slot: _start_from_slot(s, au, cn),
                inputs=[avatar_uri_box, char_name_tb],
                outputs=[*ab_with_history_outputs, *screen_outputs],
                title="最初の A/B 比較を準備中...",
                subtitle="選んだ声の周辺から2つの候補を生成しています",
            )

        for btn, fb in (
            (btn_pref_a, "prefer_a"),
            (btn_pref_b, "prefer_b"),
            (btn_near_a, "near_a"),
            (btn_near_b, "near_b"),
            (btn_neither, "neither"),
        ):
            _bind_with_loading(
                btn,
                lambda au, cn, f=fb: _on_feedback(f, au, cn),
                inputs=[avatar_uri_box, char_name_tb],
                outputs=ab_with_history_outputs,
                title="次の A/B 候補を生成中...",
                subtitle="好みに合わせて声質を調整しています",
            )

        _bind_with_loading(
            btn_expand,
            _on_expand,
            inputs=[avatar_uri_box, char_name_tb],
            outputs=ab_with_history_outputs,
            title="探索範囲を広げて生成中...",
            subtitle="少し違う方向の候補を探しています",
        )

        def _on_decide_side(side: str):
            msg = session.finalize_candidate(side)
            dd, hist_wav, hist_detail = _history_ui_state()
            return msg, dd, hist_wav, hist_detail, *_nav("test_export")

        for btn, side in ((btn_decide_a, "a"), (btn_decide_b, "b")):
            btn.click(
                lambda s=side: _on_decide_side(s),
                outputs=[export_info, history_dd, history_audio, history_detail, *screen_outputs],
                show_progress="hidden",
            )

        history_dd.change(
            session.inspect_history,
            inputs=[history_dd],
            outputs=[history_audio, history_detail],
            show_progress="hidden",
        )
        _bind_with_loading(
            history_resume_btn,
            _on_resume_from_history,
            inputs=[history_dd, avatar_uri_box, char_name_tb],
            outputs=[*ab_with_history_outputs, *screen_outputs],
            title="選択した声の周辺を準備中...",
            subtitle="この声から A/B 比較を再開します",
        )
        history_export_btn.click(
            _on_select_for_export,
            inputs=[history_dd],
            outputs=[export_info, *screen_outputs],
            show_progress="hidden",
        )
        status_timer.tick(
            session.queue.format_status,
            outputs=[queue_status_md],
            show_progress="hidden",
        )

        export_btn.click(
            session.export_current_voice,
            inputs=[voice_name_tb],
            outputs=[export_file, export_info],
            show_progress="hidden",
        )

        def _on_test_caption(
            text: str,
            caption: str,
            kv_scale: float,
            avatar_uri: str,
            char_name: str,
        ):
            wav_path = session.test_with_caption(text, caption, kv_scale)
            tc = render_discord_voice_card(
                "test",
                "生成結果",
                avatar_uri=avatar_uri,
                wav_path=wav_path,
                character_name=char_name,
            )
            return tc, wav_path

        _bind_with_loading(
            test_btn,
            _on_test_caption,
            inputs=[test_text_tb, test_caption_tb, kv_scale_slider, avatar_uri_box, char_name_tb],
            outputs=[test_card, test_wav_state],
            title="演技ボイスを生成中...",
            subtitle="セリフと感情キャプションを適用しています",
        )

    return demo
