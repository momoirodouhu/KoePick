# `scripts/` ガイド

KoePick の実行・学習・検証スクリプトを格納しています。

> [!NOTE]
> **通常のアプリ利用には学習用スクリプトの実行は不要です。**
> リポジトリ同梱の `assets/speaker_vae.pt` と `assets/vae_profile.json` をそのまま使って `scripts/run_app.py` から Web UI を起動できます。

## ディレクトリ構成

- `scripts/run_app.py`: KoePick Gradio Web UI の起動スクリプト
- `scripts/training/`: アンカー音声の生成から `SpeakerVAE` 学習、`vae_profile.json` 書き出しまでの一連の学習パイプライン
- `scripts/diagnostics/`: 音声品質計測や SLERP 補間などを単発で確認するための診断スクリプト

---

## 1. Web UI 起動 (`run_app.py`)

```bash
uv run python scripts/run_app.py --device cuda --precision bf16
```

詳しい起動オプションはルートの [`README.md`](../README.md) を参照してください。

---

## 2. 学習・データセット構築パイプライン (`scripts/training/`)

同梱の `SpeakerVAE` モデルおよび空間プロファイルを独自データで再構築・再学習したい場合、以下の順序で実行します。

### Step 1: ベースアンカー生成 (`generate_anchors.py`)

Irodori-TTS の VoiceDesign からニュートラルなアンカー音声（`.wav`）と固定長話者埋め込み（`.speaker.safetensors`）を生成します。

```bash
uv run python scripts/training/generate_anchors.py \
  --device cuda --precision bf16 \
  --preset standard \
  --output-dir data/anchors
```

- `--preset`: `compact` / `standard` / `wide` から選択
- `--female-heavy`: 女性声のバリエーションを厚めに生成
- `--resume`: 既存の `metadata.json` から中断再開

### Step 2: エッジ拡張アンカー生成 (`generate_edge_anchors.py`)

ベースアンカー群の周辺・外縁（ハスキー・ウィスパー・低音・高音など特徴的な声質）を補うための追加アンカーを生成します。波形品質・Whisper ASR による文字誤り率（CER）・既存アンカーとのコサイン類似度の 2 段階 QC を通ったサンプルのみを採用します。

```bash
uv run python scripts/training/generate_edge_anchors.py \
  --device cuda --precision bf16 \
  --existing-metadata data/anchors/metadata.json \
  --output-dir data/anchors_edge \
  --count 160
```

- `--dry-run`: 生成せずに候補カタログの統計のみ確認
- `--skip-asr`: Whisper ASR チェックをスキップ
- `--resume` / `--skip-rejected`: 中断再開・除外済み ID のスキップ

### Step 3: エッジアンカーのキュレーション (`curate_edge_anchors.py`)

生成されたエッジアンカーを音響指標（SNR・末尾エネルギー・有声率）で疑わしい順に並べ替え、ブラウザ UI または CLI で確認して問題のあるサンプルを非破壊で `rejected/` へ退避します。

```bash
# 疑わしい候補を上位 20 件表示
uv run python scripts/training/curate_edge_anchors.py --data-dir data/anchors_edge --list-suspects 20

# Gradio レビュー UI を起動
uv run python scripts/training/curate_edge_anchors.py --data-dir data/anchors_edge --ui
```

> ※ 音響指標の計算に `librosa` を使用します。

### Step 4: データセットのマージと空間分析 (`merge_and_analyze_datasets.py`)

複数のアンカーデータセットを元ディレクトリを破壊せずに統合 `metadata.json` へまとめ、空間の広がり（重心距離・PCA 分散・最近傍類似度）を計測します。

```bash
uv run python scripts/training/merge_and_analyze_datasets.py \
  --sources anchors=data/anchors/metadata.json anchors_edge=data/anchors_edge/metadata.json \
  --output-meta data/anchors_merged/metadata.json
```

### Step 5: `SpeakerVAE` の学習 (`train_speaker_vae.py`)

マージ済みの話者埋め込みから `SpeakerVAE` を学習し、再構成コサイン類似度で評価してチェックポイントを保存します。

```bash
uv run python scripts/training/train_speaker_vae.py \
  --metadata-path data/anchors_merged/metadata.json \
  --output-ckpt outputs/vae/speaker_vae.pt
```

- `--eval-audio`: 学習後に検証用サンプルの再構成・中間点・ランダム潜在ベクトルから音声を合成して聴き比べ用 WAV を出力

### Step 6: VAE プロファイル JSON の書き出し (`export_vae_index.py`)

学習済み `SpeakerVAE` とメタデータから、Web UI が参照する軽量な領域プロファイル JSON（各条件の平均・標準偏差）を出力します。

```bash
uv run python scripts/training/export_vae_index.py \
  --metadata-path data/anchors_merged/metadata.json \
  --vae-ckpt outputs/vae/speaker_vae.pt \
  --output assets/vae_profile.json
```

---

## 3. 診断・検証スクリプト (`scripts/diagnostics/`)

### SLERP 補間・キャプション重ね掛け検証 (`verify_slerp_and_caption.py`)

2 つの `.speaker.safetensors` ファイルを SLERP 補間した埋め込みから音声を合成し、さらに中間点（`t=0.5`）に対して感情キャプションの重ね掛け（`--caption`, `--speaker-kv-scale`）を検証します。

```bash
uv run python scripts/diagnostics/verify_slerp_and_caption.py \
  --embed-a path/to/a.speaker.safetensors \
  --embed-b path/to/b.speaker.safetensors \
  --device cuda --precision bf16 \
  --output-dir outputs/slerp_verify
```

### WAV 音響指標の計測 (`analyze_wav_metrics.py`)

指定した WAV ファイル群の長さ・RMS・ピーク・有声率・F0（中央値・標準偏差）・スペクトル重心を一覧表示します。

```bash
uv run python scripts/diagnostics/analyze_wav_metrics.py outputs/slerp_verify/*.wav
```

> ※ F0・スペクトル重心の計算に `librosa` が必要です（`uv run --with librosa python scripts/diagnostics/analyze_wav_metrics.py ...` 等で実行できます）。
