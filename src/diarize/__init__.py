"""Speaker diarization using pyannote.audio."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DiarizationSegment:
    """A segment with speaker label."""
    start: float  # seconds
    end: float    # seconds
    speaker_label: str  # e.g. "SPEAKER_00"
