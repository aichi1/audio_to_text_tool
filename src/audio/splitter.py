"""Split speech segments into processable chunks."""

from __future__ import annotations

from src.audio import AudioChunk, SpeechSegment


def plan_chunks(
    segments: list[SpeechSegment],
    chunk_duration_min: int = 10,
) -> list[AudioChunk]:
    """Group speech segments into chunks of approximately chunk_duration_min minutes.

    Segments are grouped sequentially. A new chunk starts when adding the next
    segment would exceed the target duration.

    Args:
        segments: List of speech segments (must be sorted by start_ms).
        chunk_duration_min: Target chunk duration in minutes.

    Returns:
        List of AudioChunk, each containing one or more SpeechSegment.
    """
    if not segments:
        return []

    chunk_duration_ms = chunk_duration_min * 60 * 1000
    chunks: list[AudioChunk] = []
    current_segments: list[SpeechSegment] = []
    current_start_ms = segments[0].start_ms
    current_speech_ms = 0

    for seg in segments:
        if current_segments and current_speech_ms + seg.duration_ms > chunk_duration_ms:
            # Finalize current chunk
            chunks.append(AudioChunk(
                start_ms=current_start_ms,
                end_ms=current_segments[-1].end_ms,
                segments=current_segments,
            ))
            current_segments = []
            current_start_ms = seg.start_ms
            current_speech_ms = 0

        current_segments.append(seg)
        current_speech_ms += seg.duration_ms

    # Finalize last chunk
    if current_segments:
        chunks.append(AudioChunk(
            start_ms=current_start_ms,
            end_ms=current_segments[-1].end_ms,
            segments=current_segments,
        ))

    return chunks
