"""Audio loading, silence detection, and chunk splitting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SpeechSegment:
    """A segment of detected speech."""
    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass
class AudioChunk:
    """A group of speech segments to process together."""
    start_ms: int
    end_ms: int
    segments: list[SpeechSegment]

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    @property
    def speech_duration_ms(self) -> int:
        return sum(s.duration_ms for s in self.segments)
