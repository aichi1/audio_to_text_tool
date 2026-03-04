# Meeting Transcriber

MP3音声ファイルから話者分離付き文字起こしを行い、Markdownで出力するCLIツール。

## 前提条件

- Python 3.10+
- ffmpeg (`sudo apt install ffmpeg`)
- HuggingFace アカウント + アクセストークン（pyannote.audio用）
  - https://huggingface.co/settings/tokens でトークン取得
  - https://huggingface.co/pyannote/speaker-diarization-3.1 で利用規約に同意

## インストール

```bash
# 仮想環境の作成
python3 -m venv venv
source venv/bin/activate

# PyTorch (CPU版)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 依存パッケージ
pip install faster-whisper pyannote-audio pydub pyyaml tqdm

# 開発用（テスト実行に必要）
pip install pytest
```

## 使い方

### 基本的な文字起こし

```bash
# HuggingFaceトークンを設定（settings/default.yaml の diarization.use_auth_token に記載）
# または環境変数で設定

# 単一ファイルの処理
python3 -m src process recording.mp3

# 出力先指定
python3 -m src process recording.mp3 -o transcript.md

# 言語・モデルサイズ指定
python3 -m src process recording.mp3 --language ja --model-size small
```

### 無音検出のみ（ドライラン）

処理前に音声の無音/発話比率を確認できます。

```bash
python3 -m src process recording.mp3 --dry-run
```

### 中断からの再開

長時間処理が中断された場合、チェックポイントから再開できます。

```bash
python3 -m src process recording.mp3 --resume
```

### ディレクトリ一括処理

```bash
python3 -m src process-dir /path/to/recordings/ --output-dir /path/to/transcripts/
```

### 設定確認

```bash
python3 -m src show-config
```

## 設定ファイル

`settings/default.yaml` で各種パラメータを調整できます。

| セクション | 項目 | デフォルト | 説明 |
|---|---|---|---|
| audio | silence_threshold_db | -40 | 無音判定の閾値 (dBFS) |
| audio | min_silence_duration_ms | 2000 | 無音と判定する最小時間 |
| audio | chunk_duration_min | 10 | 処理チャンクの目標時間(分) |
| whisper | model_size | small | Whisperモデルサイズ |
| whisper | language | ja | 言語コード |
| whisper | compute_type | int8 | 量子化タイプ (CPU最適化) |
| whisper | cpu_threads | 4 | CPUスレッド数 |
| diarization | use_auth_token | "" | HuggingFaceトークン |

## テスト

```bash
source venv/bin/activate
python3 -m pytest tests/ -v
```

## トラブルシューティング

### `ffmpeg not found`
```bash
sudo apt install ffmpeg  # Ubuntu/Debian
brew install ffmpeg      # macOS
```

### `HuggingFace auth token is required`
`settings/default.yaml` の `diarization.use_auth_token` にトークンを設定してください。

### メモリ不足
`settings/default.yaml` の `audio.chunk_duration_min` を小さくしてください（例: 5）。

### 処理が遅い
- `whisper.model_size` を `tiny` または `base` に変更（精度は低下）
- `whisper.cpu_threads` をCPUコア数に合わせて調整
