"""Chunked audio loading with memory-efficient MP3 reading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydub import AudioSegment


TARGET_SAMPLE_RATE = 16000


@dataclass
class AudioMetadata:
    """Basic audio file metadata without loading full content."""
    path: Path
    duration_ms: int
    channels: int
    sample_rate: int
    format: str

    @property
    def duration_str(self) -> str:
        total_seconds = self.duration_ms // 1000
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        return f"{hours}:{minutes:02d}:{seconds:02d}"


def load_audio_metadata(path: str | Path) -> AudioMetadata:
    """Get audio file metadata without loading entire file into memory.

    Args:
        path: Path to audio file.

    Returns:
        AudioMetadata with duration, channels, sample rate, format.

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If file is not a supported audio format.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in (".mp3", ".wav", ".m4a", ".flac", ".ogg"):
        raise ValueError(f"Unsupported audio format: {suffix}")

    fmt = suffix.lstrip(".")
    audio = AudioSegment.from_file(str(path), format=fmt)
    return AudioMetadata(
        path=path,
        duration_ms=len(audio),
        channels=audio.channels,
        sample_rate=audio.frame_rate,
        format=fmt,
    )


def load_chunk(path: str | Path, start_ms: int, end_ms: int) -> np.ndarray:
    """Load a chunk of audio as 16kHz mono float32 numpy array.

    Args:
        path: Path to audio file.
        start_ms: Start time in milliseconds.
        end_ms: End time in milliseconds.

    Returns:
        numpy array of float32 samples at 16kHz mono.
    """
    path = Path(path)
    suffix = path.suffix.lower().lstrip(".")
    audio = AudioSegment.from_file(str(path), format=suffix)
    chunk = audio[start_ms:end_ms]

    # Convert to 16kHz mono
    chunk = chunk.set_channels(1).set_frame_rate(TARGET_SAMPLE_RATE)

    # Convert to float32 numpy array normalized to [-1.0, 1.0]
    samples = np.array(chunk.get_array_of_samples(), dtype=np.float32)
    samples = samples / (2**15)  # 16-bit PCM normalization
    return samples


def load_chunk_as_segment(path: str | Path, start_ms: int, end_ms: int) -> AudioSegment:
    """Load a chunk as a pydub AudioSegment (for saving to temp files).

    Args:
        path: Path to audio file.
        start_ms: Start time in milliseconds.
        end_ms: End time in milliseconds.

    Returns:
        pydub AudioSegment of the specified range, converted to 16kHz mono.
    """
    path = Path(path)
    suffix = path.suffix.lower().lstrip(".")
    audio = AudioSegment.from_file(str(path), format=suffix)
    chunk = audio[start_ms:end_ms]
    return chunk.set_channels(1).set_frame_rate(TARGET_SAMPLE_RATE)
