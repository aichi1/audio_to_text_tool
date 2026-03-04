"""Align transcription segments with speaker diarization results."""

from __future__ import annotations

from src.transcribe import TranscriptSegment
from src.diarize import DiarizationSegment
from src.merge import MergedSegment


def align_transcript_with_speakers(
    transcript_segments: list[TranscriptSegment],
    diarization_segments: list[DiarizationSegment],
    chunk_offset_s: float = 0.0,
) -> list[MergedSegment]:
    """Assign speaker labels to transcript segments based on time overlap.

    For each transcript segment, finds the diarization segment with the
    greatest overlap and assigns that speaker label.

    Args:
        transcript_segments: Transcribed text with relative timestamps.
        diarization_segments: Speaker labels with relative timestamps.
        chunk_offset_s: Offset in seconds to convert to absolute time.

    Returns:
        List of MergedSegment with absolute timestamps and speaker labels.
    """
    results = []
    for tseg in transcript_segments:
        speaker = _find_best_speaker(tseg, diarization_segments)
        results.append(MergedSegment(
            start=tseg.start + chunk_offset_s,
            end=tseg.end + chunk_offset_s,
            speaker=speaker,
            text=tseg.text,
        ))
    return results


def _find_best_speaker(
    tseg: TranscriptSegment,
    diarization_segments: list[DiarizationSegment],
) -> str:
    """Find the speaker with maximum overlap for a transcript segment."""
    if not diarization_segments:
        return "Unknown"

    best_speaker = "Unknown"
    best_overlap = 0.0

    for dseg in diarization_segments:
        overlap_start = max(tseg.start, dseg.start)
        overlap_end = min(tseg.end, dseg.end)
        overlap = max(0.0, overlap_end - overlap_start)

        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = dseg.speaker_label

    return best_speaker


def reconcile_speakers_across_chunks(
    chunk_results: list[list[MergedSegment]],
) -> list[MergedSegment]:
    """Reconcile speaker labels across chunks and normalize to "Speaker N".

    Uses a boundary heuristic: if the last speaker in chunk N matches
    the first speaker in chunk N+1 (by label), they are mapped to the
    same normalized speaker.

    Args:
        chunk_results: List of per-chunk MergedSegment lists.

    Returns:
        Flat list of MergedSegment with normalized speaker labels.
    """
    if not chunk_results:
        return []

    # Build global speaker mapping
    speaker_map: dict[str, str] = {}
    next_speaker_num = 1

    for chunk_idx, chunk in enumerate(chunk_results):
        for seg in chunk:
            raw_label = seg.speaker
            if raw_label == "Unknown":
                continue

            # For cross-chunk consistency: create composite key with chunk index
            # to handle same raw label in different chunks being different speakers
            if chunk_idx == 0:
                # First chunk: assign new numbers directly
                if raw_label not in speaker_map:
                    speaker_map[raw_label] = f"Speaker {next_speaker_num}"
                    next_speaker_num += 1
            else:
                chunk_key = f"chunk{chunk_idx}_{raw_label}"
                if chunk_key not in speaker_map:
                    # Check boundary: does previous chunk end with a speaker
                    # that matches this chunk's first speaker?
                    prev_chunk = chunk_results[chunk_idx - 1]
                    mapped = _try_boundary_match(
                        prev_chunk, chunk, raw_label, speaker_map, chunk_idx,
                    )
                    if mapped:
                        speaker_map[chunk_key] = mapped
                    else:
                        speaker_map[chunk_key] = f"Speaker {next_speaker_num}"
                        next_speaker_num += 1

    # Apply mapping to all segments
    all_segments = []
    for chunk_idx, chunk in enumerate(chunk_results):
        for seg in chunk:
            if seg.speaker == "Unknown":
                normalized = "Unknown"
            elif chunk_idx == 0:
                normalized = speaker_map.get(seg.speaker, seg.speaker)
            else:
                chunk_key = f"chunk{chunk_idx}_{seg.speaker}"
                normalized = speaker_map.get(chunk_key, seg.speaker)

            all_segments.append(MergedSegment(
                start=seg.start,
                end=seg.end,
                speaker=normalized,
                text=seg.text,
            ))

    return all_segments


def _try_boundary_match(
    prev_chunk: list[MergedSegment],
    curr_chunk: list[MergedSegment],
    raw_label: str,
    speaker_map: dict[str, str],
    chunk_idx: int,
) -> str | None:
    """Try to match a speaker label across chunk boundary.

    If the first segment of current chunk has the same raw label as
    the last segment of previous chunk, map to the same normalized speaker.
    """
    if not prev_chunk or not curr_chunk:
        return None

    # Get first non-Unknown segment in current chunk
    first_in_curr = None
    for seg in curr_chunk:
        if seg.speaker != "Unknown":
            first_in_curr = seg
            break

    if first_in_curr is None or first_in_curr.speaker != raw_label:
        return None

    # Get last non-Unknown segment in previous chunk
    last_in_prev = None
    for seg in reversed(prev_chunk):
        if seg.speaker != "Unknown":
            last_in_prev = seg
            break

    if last_in_prev is None:
        return None

    # Look up previous speaker's normalized name
    prev_raw = last_in_prev.speaker
    if chunk_idx - 1 == 0:
        prev_normalized = speaker_map.get(prev_raw)
    else:
        prev_key = f"chunk{chunk_idx - 1}_{prev_raw}"
        prev_normalized = speaker_map.get(prev_key)

    # If previous chunk's last speaker has same raw label pattern, map together
    # This is a simple heuristic - in practice, embedding similarity would be better
    if prev_normalized and prev_raw == raw_label:
        return prev_normalized

    return None
