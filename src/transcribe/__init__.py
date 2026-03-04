"""Speech-to-text transcription using faster-whisper."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TranscriptSegment:
    """A segment of transcribed text with timestamps."""
    start: float  # seconds relative to chunk start
    end: float    # seconds relative to chunk start
    text: str
