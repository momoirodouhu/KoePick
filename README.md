# KoePick

[Irodori-TTS](https://github.com/Aratako/Irodori-TTS) のスピーカー埋め込み空間を圧縮した `SpeakerVAE` 上で、A/B 比較（PairwiseGP）を繰り返しながら直感的に好みの声質を探索・エクスポートできる Gradio Web UI です。

## 特徴

- **アンカー音声データ不要**: 同梱の `assets/speaker_vae.pt` と `assets/vae_profile.json` のみで連続潜在空間から声を探索できます。
- **3ステップの声質探索**:
  1. 性別・年齢感・質感の条件から代表 3 パターンをサンプリングして試聴
  2. A/B 比較（「A/B が好き」「微調整」「どちらも違う」「方向性を広げる」）で好みへ収束
  3. 任意のセリフ・感情キャプションで演技テストし、`.speaker.safetensors` として保存

## セットアップ

Python 3.11〜3.13 と [uv](https://docs.astral.sh/uv/) の利用を想定しています。

```bash
# CUDA 12.8 環境の場合
uv sync --extra cu128

# CPU 環境の場合
uv sync --extra cpu
```

## 起動方法

```bash
# GPU (CUDA) で起動
uv run python scripts/run_app.py --device cuda --precision bf16

# CPU で起動
uv run python scripts/run_app.py --device cpu

# TTS モデルを読み込まずに UI・探索ロジックだけ試すモックモード
uv run python scripts/run_app.py --mock
```

起動後、ブラウザで `http://127.0.0.1:7860` を開きます。

### 主なオプション

- `--profile-path`: VAE 領域プロファイル JSON のパス（既定: `assets/vae_profile.json`）
- `--vae-ckpt`: `SpeakerVAE` チェックポイントのパス（既定: `assets/speaker_vae.pt`）
- `--hf-checkpoint`: Hugging Face 上の Irodori-TTS チェックポイント（既定: `phasefield-audio/Irodori-TTS-v4.1-Anime/int8-dynamic`）
- `--checkpoint`: ローカルの Irodori-TTS チェックポイントパス（指定時は `--hf-checkpoint` より優先）
- `--server-name` / `--server-port`: Gradio サーバーのホスト・ポート（既定: `127.0.0.1:7860`）

## 開発・テスト

```bash
uv sync --extra cpu --extra dev
uv run pytest -q
uv run ruff check src scripts tests
```

## リポジトリ構成とスクリプト

- `src/koepick/`: 探索ロジック（PairwiseGP / `SpeakerVAE`）、音声品質チェック、Gradio UI 本体
- `assets/`: 事前学習済みの `speaker_vae.pt` と領域プロファイル `vae_profile.json`
- `scripts/run_app.py`: Web UI 起動スクリプト
- `scripts/training/`: アンカー生成から `SpeakerVAE` 学習・エクスポートまでの学習パイプライン（通常利用では実行不要）
- `scripts/diagnostics/`: WAV 音響指標計測や SLERP 補間検証などの診断ツール

学習・検証用スクリプトの詳しい使い方は [scripts/README.md](scripts/README.md) を参照してください。

## ライセンス

本リポジトリのコードおよび同梱アセット（`assets/speaker_vae.pt`, `assets/vae_profile.json`）は [MIT License](LICENSE) の下で公開されています。

推論時に使用・自動取得される [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) および `phasefield-audio/Irodori-TTS-v4.1-Anime` チェックポイントは、各リポジトリ・モデルカードのライセンス（MIT License）および倫理的利用ガイドライン（無断の音声クローンやなりすましの禁止等）に従ってご利用ください。
