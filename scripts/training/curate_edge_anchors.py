"""Interactive & CLI curation tool for reviewing and removing problematic edge anchors.

Instead of auto-deleting samples based on heuristic thresholds (which can cause
false positives on extreme husky/breathy voices), this tool:
1. Ranks samples by acoustic suspicion metrics (low SNR, high tail energy, etc.)
   purely for review ordering.
2. Persists `"review_status": "ok"` in `metadata.json` when the user marks a
   sample as OK, so interrupted sessions resume from unreviewed items and clearly
   indicate when all items have been checked.
3. Moves rejected files to `rejected/` (non-destructive) and updates `metadata.json`
   so `generate_edge_anchors.py --resume` can refill the exact missing slots.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def _compute_metrics(wav_path: Path) -> dict[str, float]:
    y, sr = sf.read(str(wav_path))
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    dur = float(len(y)) / float(sr)
    rms = float(np.sqrt(np.mean(y**2)))
    frame_rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    p10, p90 = np.percentile(frame_rms, [10, 90])
    snr_db = float(20.0 * np.log10((p90 + 1e-7) / (p10 + 1e-7)))
    active_ratio = float(np.mean(frame_rms > (rms * 0.25)))
    tail = y[int(-0.5 * sr) :]
    tail_ratio = float(np.sqrt(np.mean(tail**2))) / (rms + 1e-7)

    # Suspicion score purely for sorting worst candidates first
    suspicion = 0.0
    if snr_db < 35.0:
        suspicion += (35.0 - snr_db) * 0.5
    if tail_ratio > 0.3:
        suspicion += (tail_ratio - 0.3) * 10.0
    if active_ratio > 0.80:
        suspicion += (active_ratio - 0.80) * 20.0
    return {
        "dur": round(dur, 2),
        "snr_db": round(snr_db, 1),
        "active": round(active_ratio, 2),
        "tail": round(tail_ratio, 2),
        "suspicion": round(suspicion, 2),
    }


def _load_metadata(meta_path: Path) -> list[dict]:
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _save_metadata(meta_path: Path, items: list[dict]) -> None:
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(meta_path)


def mark_anchor_ok(data_dir: Path, anchor_id: str) -> tuple[int, int]:
    """Persist `review_status = 'ok'` for `anchor_id` in `metadata.json`.

    Returns `(ok_count, total_count)`.
    """
    meta_path = data_dir / "metadata.json"
    items = _load_metadata(meta_path)
    ok_count = 0
    for item in items:
        if item["anchor_id"] == anchor_id:
            item["review_status"] = "ok"
        if item.get("review_status") == "ok":
            ok_count += 1
    _save_metadata(meta_path, items)
    return ok_count, len(items)


def remove_anchors(
    data_dir: Path,
    target_ids: set[str],
) -> tuple[int, int]:
    """Move rejected anchor WAV/embedding files to `rejected/` and update `metadata.json`."""
    meta_path = data_dir / "metadata.json"
    items = _load_metadata(meta_path)
    rejected_dir = data_dir / "rejected"
    rejected_dir.mkdir(parents=True, exist_ok=True)

    kept: list[dict] = []
    removed_count = 0
    for item in items:
        aid = item["anchor_id"]
        if aid in target_ids:
            for key in ("wav_path", "embed_path"):
                src = Path(item[key])
                if src.is_file():
                    shutil.move(str(src), str(rejected_dir / src.name))
            removed_count += 1
        else:
            kept.append(item)

    if removed_count > 0:
        _save_metadata(meta_path, kept)
    return removed_count, len(kept)


def launch_ui(data_dir: Path, *, port: int = 7861) -> None:
    """Launch a lightweight Gradio UI sorted by acoustic suspicion score."""
    import gradio as gr

    meta_path = data_dir / "metadata.json"
    items = _load_metadata(meta_path)
    print(f"[curate] Computing acoustic metrics for {len(items)} samples...")
    metrics_by_id: dict[str, dict[str, float]] = {}
    for item in items:
        wav_path = Path(item["wav_path"])
        metrics_by_id[item["anchor_id"]] = (
            _compute_metrics(wav_path) if wav_path.is_file() else {"suspicion": 999.0}
        )

    def _build_queue(unreviewed_only: bool) -> tuple[list[dict], int, int]:
        all_items = _load_metadata(meta_path)
        ok_count = sum(1 for x in all_items if x.get("review_status") == "ok")
        filtered = (
            [x for x in all_items if x.get("review_status") != "ok"]
            if unreviewed_only
            else list(all_items)
        )
        filtered.sort(
            key=lambda x: -metrics_by_id.get(x["anchor_id"], {}).get("suspicion", 0.0)
        )
        return filtered, ok_count, len(all_items)

    def _render(idx: int, unreviewed_only: bool):
        queue, ok_count, total_count = _build_queue(unreviewed_only)
        unreviewed_count = total_count - ok_count
        summary = (
            f"**進捗**: 確認済み `{ok_count} / {total_count}` 件 "
            f"（未確認: `{unreviewed_count}` 件）"
        )
        if not queue:
            done_msg = (
                "### 🎉 未確認のサンプルはすべてチェック完了しました！"
                if unreviewed_only and total_count > 0
                else "### データがありません。"
            )
            return None, done_msg, summary, 0, ""

        idx = max(0, min(idx, len(queue) - 1))
        item = queue[idx]
        m = metrics_by_id.get(item["anchor_id"], {})
        qc = item.get("qc", {})
        rev = item.get("review_status", "unreviewed")
        info = (
            f"### `{item['anchor_id']}` (`{idx + 1} / {len(queue)}`) — status: `{rev}`\n"
            f"- **Pool / Attr**: `{item.get('pool')}` | `{item.get('gender')}` / "
            f"`{item.get('age')}` / `{item.get('domain')}` (atypical={item.get('atypicality_score')})\n"
            f"- **Metrics**: `suspicion={m.get('suspicion')}` | `snr={m.get('snr_db')}dB` | "
            f"`tail={m.get('tail')}` | `active={m.get('active')}` | `dur={m.get('dur')}s`\n"
            f"- **QC**: `cer={qc.get('cer')}` | `max_sim={qc.get('max_sim')}`\n"
            f"- **Caption**: {item.get('caption')}"
        )
        return item["wav_path"], info, summary, idx, ""

    with gr.Blocks(title="KoePick Edge Anchor Curation") as demo:
        gr.Markdown("## KoePick Edge Anchor 試聴・除外ツール（怪しい順にソート済み）")
        idx_state = gr.State(0)
        unreviewed_chk = gr.Checkbox(value=True, label="未確認のみ表示（再開時は自動で続きから）")
        progress_md = gr.Markdown("")
        audio_player = gr.Audio(label="音声プレビュー", type="filepath", autoplay=True)
        info_md = gr.Markdown("")
        status_md = gr.Markdown("")

        with gr.Row():
            btn_prev = gr.Button("← 前へ（スキップ）")
            btn_skip = gr.Button("スキップ・次へ →")
            btn_ok = gr.Button("問題なし（保存して次へ）", variant="primary")
            btn_reject = gr.Button("問題あり（除外して次へ）", variant="stop")

        def on_load(unreviewed_only: bool):
            return _render(0, unreviewed_only)

        def on_step(cur_idx: int, delta: int, unreviewed_only: bool):
            return _render(cur_idx + delta, unreviewed_only)

        def on_ok(cur_idx: int, unreviewed_only: bool):
            queue, _, _ = _build_queue(unreviewed_only)
            if not queue:
                return _render(0, unreviewed_only)
            cur_idx = max(0, min(cur_idx, len(queue) - 1))
            aid = queue[cur_idx]["anchor_id"]
            ok_count, total_count = mark_anchor_ok(data_dir, aid)
            next_idx = cur_idx if unreviewed_only else cur_idx + 1
            wav, info, summary, final_idx, _ = _render(next_idx, unreviewed_only)
            msg = f"保存しました（問題なし）: `{aid}` （確認済み {ok_count}/{total_count}）"
            return wav, info, summary, final_idx, msg

        def on_reject(cur_idx: int, unreviewed_only: bool):
            queue, _, _ = _build_queue(unreviewed_only)
            if not queue:
                return _render(0, unreviewed_only)
            cur_idx = max(0, min(cur_idx, len(queue) - 1))
            aid = queue[cur_idx]["anchor_id"]
            removed, remaining = remove_anchors(data_dir, {aid})
            wav, info, summary, final_idx, _ = _render(cur_idx, unreviewed_only)
            msg = f"除外しました: `{aid}` (removed={removed}, 残り={remaining}件)"
            return wav, info, summary, final_idx, msg

        demo.load(
            on_load,
            inputs=[unreviewed_chk],
            outputs=[audio_player, info_md, progress_md, idx_state, status_md],
        )
        unreviewed_chk.change(
            on_load,
            inputs=[unreviewed_chk],
            outputs=[audio_player, info_md, progress_md, idx_state, status_md],
        )
        btn_prev.click(
            lambda i, u: on_step(i, -1, u),
            inputs=[idx_state, unreviewed_chk],
            outputs=[audio_player, info_md, progress_md, idx_state, status_md],
        )
        btn_skip.click(
            lambda i, u: on_step(i, 1, u),
            inputs=[idx_state, unreviewed_chk],
            outputs=[audio_player, info_md, progress_md, idx_state, status_md],
        )
        btn_ok.click(
            on_ok,
            inputs=[idx_state, unreviewed_chk],
            outputs=[audio_player, info_md, progress_md, idx_state, status_md],
        )
        btn_reject.click(
            on_reject,
            inputs=[idx_state, unreviewed_chk],
            outputs=[audio_player, info_md, progress_md, idx_state, status_md],
        )

    demo.launch(server_name="127.0.0.1", server_port=port)


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate and remove problematic edge anchors.")
    parser.add_argument("--data-dir", default="data/anchors_edge")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio review UI.")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument(
        "--list-suspects",
        type=int,
        default=0,
        help="Print top N acoustically suspicious samples without modifying files.",
    )
    parser.add_argument("--remove", nargs="+", default=None, help="Anchor IDs (or filenames) to remove.")
    parser.add_argument("--remove-file", default=None, help="Text file with one anchor ID per line.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.remove or args.remove_file:
        targets: set[str] = set()
        if args.remove:
            for raw in args.remove:
                targets.add(Path(raw).stem.replace(".speaker", ""))
        if args.remove_file:
            for line in Path(args.remove_file).read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    targets.add(Path(s).stem.replace(".speaker", ""))
        removed, remaining = remove_anchors(data_dir, targets)
        print(f"[curate] Removed {removed} anchor(s) -> moved to {data_dir / 'rejected'}. Remaining: {remaining}")
        return

    if args.list_suspects > 0:
        items = _load_metadata(data_dir / "metadata.json")
        scored = []
        for item in items:
            m = _compute_metrics(Path(item["wav_path"]))
            scored.append((m["suspicion"], item["anchor_id"], m))
        scored.sort(key=lambda x: -x[0])
        for susp, aid, m in scored[: args.list_suspects]:
            print(f"{susp:5.2f}  {aid}  snr={m['snr_db']}dB tail={m['tail']} active={m['active']} dur={m['dur']}s")
        return

    if args.ui:
        launch_ui(data_dir, port=args.port)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
