"""Merge transcription and diarization results."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MergedSegment:
    """A transcribed segment with speaker label and absolute timestamps."""
    start: float     # absolute seconds from file start
    end: float       # absolute seconds from file start
    speaker: str     # normalized label e.g. "Speaker 1"
    text: str
