"""Tests for transcript-speaker alignment and cross-chunk reconciliation."""

from src.transcribe import TranscriptSegment
from src.diarize import DiarizationSegment
from src.merge import MergedSegment
from src.merge.aligner import (
    align_transcript_with_speakers,
    reconcile_speakers_across_chunks,
)


class TestAlignTranscriptWithSpeakers:
    def test_empty_inputs(self):
        result = align_transcript_with_speakers([], [])
        assert result == []

    def test_no_diarization(self):
        tsegments = [TranscriptSegment(0.0, 2.0, "hello")]
        result = align_transcript_with_speakers(tsegments, [])
        assert len(result) == 1
        assert result[0].speaker == "Unknown"
        assert result[0].text == "hello"

    def test_single_speaker(self):
        tsegments = [
            TranscriptSegment(0.0, 2.0, "hello"),
            TranscriptSegment(2.0, 4.0, "world"),
        ]
        dsegments = [
            DiarizationSegment(0.0, 5.0, "SPEAKER_00"),
        ]
        result = align_transcript_with_speakers(tsegments, dsegments)
        assert len(result) == 2
        assert result[0].speaker == "SPEAKER_00"
        assert result[1].speaker == "SPEAKER_00"

    def test_two_speakers(self):
        tsegments = [
            TranscriptSegment(0.0, 2.0, "hello"),
            TranscriptSegment(3.0, 5.0, "hi there"),
        ]
        dsegments = [
            DiarizationSegment(0.0, 2.5, "SPEAKER_00"),
            DiarizationSegment(2.5, 5.0, "SPEAKER_01"),
        ]
        result = align_transcript_with_speakers(tsegments, dsegments)
        assert result[0].speaker == "SPEAKER_00"
        assert result[1].speaker == "SPEAKER_01"

    def test_chunk_offset(self):
        tsegments = [TranscriptSegment(0.0, 2.0, "hello")]
        dsegments = [DiarizationSegment(0.0, 3.0, "SPEAKER_00")]
        result = align_transcript_with_speakers(tsegments, dsegments, chunk_offset_s=60.0)
        assert result[0].start == 60.0
        assert result[0].end == 62.0

    def test_majority_overlap(self):
        # Transcript segment overlaps with two diarization segments
        # SPEAKER_00: 0-1.5s (overlap = 1.5s)
        # SPEAKER_01: 1.5-5s (overlap = 0.5s)
        tsegments = [TranscriptSegment(0.0, 2.0, "hello")]
        dsegments = [
            DiarizationSegment(0.0, 1.5, "SPEAKER_00"),
            DiarizationSegment(1.5, 5.0, "SPEAKER_01"),
        ]
        result = align_transcript_with_speakers(tsegments, dsegments)
        assert result[0].speaker == "SPEAKER_00"  # larger overlap


class TestReconcileSpeakersAcrossChunks:
    def test_empty(self):
        result = reconcile_speakers_across_chunks([])
        assert result == []

    def test_single_chunk(self):
        chunk = [
            MergedSegment(0.0, 2.0, "SPEAKER_00", "hello"),
            MergedSegment(2.0, 4.0, "SPEAKER_01", "hi"),
        ]
        result = reconcile_speakers_across_chunks([chunk])
        assert result[0].speaker == "Speaker 1"
        assert result[1].speaker == "Speaker 2"

    def test_two_chunks_same_speaker_continues(self):
        chunk1 = [
            MergedSegment(0.0, 2.0, "SPEAKER_00", "hello"),
        ]
        chunk2 = [
            MergedSegment(600.0, 602.0, "SPEAKER_00", "continuing"),
        ]
        result = reconcile_speakers_across_chunks([chunk1, chunk2])
        assert result[0].speaker == "Speaker 1"
        assert result[1].speaker == "Speaker 1"

    def test_unknown_speaker_preserved(self):
        chunk = [
            MergedSegment(0.0, 2.0, "Unknown", "noise"),
        ]
        result = reconcile_speakers_across_chunks([chunk])
        assert result[0].speaker == "Unknown"

    def test_speaker_numbering_starts_at_1(self):
        chunk = [
            MergedSegment(0.0, 1.0, "SPEAKER_00", "a"),
            MergedSegment(1.0, 2.0, "SPEAKER_01", "b"),
            MergedSegment(2.0, 3.0, "SPEAKER_02", "c"),
        ]
        result = reconcile_speakers_across_chunks([chunk])
        speakers = [r.speaker for r in result]
        assert speakers == ["Speaker 1", "Speaker 2", "Speaker 3"]
