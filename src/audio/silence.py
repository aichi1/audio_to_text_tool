"""Speech/silence detection using Silero VAD with pydub fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from pydub import AudioSegment

from src.audio import SpeechSegment
from src.audio.loader import TARGET_SAMPLE_RATE

logger = logging.getLogger(__name__)

# Window size for streaming VAD processing
VAD_WINDOW_MS = 30_000  # 30 seconds


def detect_speech_segments(
    audio_path: str | Path,
    config: dict[str, Any],
) -> list[SpeechSegment]:
    """Detect speech segments in audio file using Silero VAD.

    Processes audio in streaming 30-second windows to keep memory constant.
    Falls back to pydub energy-based detection if Silero VAD is unavailable.

    Args:
        audio_path: Path to audio file.
        config: Audio configuration dict with silence_threshold_db,
                min_silence_duration_ms, min_speech_duration_ms.

    Returns:
        List of SpeechSegment with start_ms and end_ms.
    """
    try:
        return _detect_with_silero(audio_path, config)
    except Exception as e:
        logger.warning("Silero VAD failed (%s), falling back to energy-based detection", e)
        return _detect_with_pydub(audio_path, config)


def _detect_with_silero(
    audio_path: str | Path,
    config: dict[str, Any],
) -> list[SpeechSegment]:
    """Speech detection using Silero VAD model."""
    import torch

    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )
    (get_speech_timestamps, _, _, _, _) = utils

    audio_path = Path(audio_path)
    suffix = audio_path.suffix.lower().lstrip(".")
    audio = AudioSegment.from_file(str(audio_path), format=suffix)
    audio = audio.set_channels(1).set_frame_rate(TARGET_SAMPLE_RATE)
    total_ms = len(audio)

    min_speech_ms = config.get("min_speech_duration_ms", 500)
    min_silence_ms = config.get("min_silence_duration_ms", 2000)

    all_segments: list[SpeechSegment] = []
    offset_ms = 0

    while offset_ms < total_ms:
        end_ms = min(offset_ms + VAD_WINDOW_MS, total_ms)
        window = audio[offset_ms:end_ms]

        samples = np.array(window.get_array_of_samples(), dtype=np.float32)
        samples = samples / (2**15)
        tensor = torch.FloatTensor(samples)

        timestamps = get_speech_timestamps(
            tensor,
            model,
            sampling_rate=TARGET_SAMPLE_RATE,
            min_speech_duration_ms=min_speech_ms,
            min_silence_duration_ms=min_silence_ms,
        )

        for ts in timestamps:
            start = offset_ms + int(ts["start"] / TARGET_SAMPLE_RATE * 1000)
            end = offset_ms + int(ts["end"] / TARGET_SAMPLE_RATE * 1000)
            all_segments.append(SpeechSegment(start_ms=start, end_ms=end))

        model.reset_states()
        offset_ms = end_ms

    return _merge_adjacent_segments(all_segments, min_silence_ms)


def _detect_with_pydub(
    audio_path: str | Path,
    config: dict[str, Any],
) -> list[SpeechSegment]:
    """Fallback: energy-based speech detection using pydub."""
    from pydub.silence import detect_nonsilent

    audio_path = Path(audio_path)
    suffix = audio_path.suffix.lower().lstrip(".")
    audio = AudioSegment.from_file(str(audio_path), format=suffix)
    audio = audio.set_channels(1).set_frame_rate(TARGET_SAMPLE_RATE)

    threshold_db = config.get("silence_threshold_db", -40)
    min_silence_ms = config.get("min_silence_duration_ms", 2000)
    min_speech_ms = config.get("min_speech_duration_ms", 500)

    nonsilent_ranges = detect_nonsilent(
        audio,
        min_silence_len=min_silence_ms,
        silence_thresh=threshold_db,
    )

    segments = []
    for start, end in nonsilent_ranges:
        if (end - start) >= min_speech_ms:
            segments.append(SpeechSegment(start_ms=start, end_ms=end))

    return segments


def _merge_adjacent_segments(
    segments: list[SpeechSegment],
    min_gap_ms: int,
) -> list[SpeechSegment]:
    """Merge segments that are closer than min_gap_ms."""
    if not segments:
        return []

    merged = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if seg.start_ms - prev.end_ms < min_gap_ms:
            merged[-1] = SpeechSegment(start_ms=prev.start_ms, end_ms=seg.end_ms)
        else:
            merged.append(seg)
    return merged
