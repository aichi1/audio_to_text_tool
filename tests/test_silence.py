"""Tests for audio silence detection and chunk splitting."""

from src.audio import SpeechSegment, AudioChunk
from src.audio.splitter import plan_chunks
from src.audio.silence import _merge_adjacent_segments


class TestSpeechSegment:
    def test_duration(self):
        seg = SpeechSegment(start_ms=1000, end_ms=5000)
        assert seg.duration_ms == 4000

    def test_zero_duration(self):
        seg = SpeechSegment(start_ms=1000, end_ms=1000)
        assert seg.duration_ms == 0


class TestMergeAdjacentSegments:
    def test_no_segments(self):
        result = _merge_adjacent_segments([], min_gap_ms=2000)
        assert result == []

    def test_single_segment(self):
        segments = [SpeechSegment(0, 1000)]
        result = _merge_adjacent_segments(segments, min_gap_ms=2000)
        assert len(result) == 1
        assert result[0].start_ms == 0
        assert result[0].end_ms == 1000

    def test_merge_close_segments(self):
        segments = [
            SpeechSegment(0, 1000),
            SpeechSegment(1500, 3000),  # gap = 500ms < 2000ms
        ]
        result = _merge_adjacent_segments(segments, min_gap_ms=2000)
        assert len(result) == 1
        assert result[0].start_ms == 0
        assert result[0].end_ms == 3000

    def test_keep_distant_segments(self):
        segments = [
            SpeechSegment(0, 1000),
            SpeechSegment(5000, 6000),  # gap = 4000ms > 2000ms
        ]
        result = _merge_adjacent_segments(segments, min_gap_ms=2000)
        assert len(result) == 2

    def test_mixed_merge(self):
        segments = [
            SpeechSegment(0, 1000),
            SpeechSegment(1500, 2000),   # close to first -> merge
            SpeechSegment(10000, 11000), # far -> new segment
            SpeechSegment(11500, 12000), # close to third -> merge
        ]
        result = _merge_adjacent_segments(segments, min_gap_ms=2000)
        assert len(result) == 2
        assert result[0].start_ms == 0
        assert result[0].end_ms == 2000
        assert result[1].start_ms == 10000
        assert result[1].end_ms == 12000


class TestPlanChunks:
    def test_empty_segments(self):
        result = plan_chunks([], chunk_duration_min=10)
        assert result == []

    def test_single_short_segment(self):
        segments = [SpeechSegment(0, 60_000)]  # 1 minute
        result = plan_chunks(segments, chunk_duration_min=10)
        assert len(result) == 1
        assert len(result[0].segments) == 1

    def test_splits_at_chunk_boundary(self):
        # 3 segments of 5 minutes each = 15 minutes total
        # With chunk_duration_min=10, should split into 2 chunks
        segments = [
            SpeechSegment(0, 300_000),        # 5 min
            SpeechSegment(300_000, 600_000),   # 5 min
            SpeechSegment(600_000, 900_000),   # 5 min
        ]
        result = plan_chunks(segments, chunk_duration_min=10)
        assert len(result) == 2
        # First chunk: 2 segments (10 min)
        assert len(result[0].segments) == 2
        # Second chunk: 1 segment (5 min)
        assert len(result[1].segments) == 1

    def test_chunk_speech_duration(self):
        segments = [
            SpeechSegment(0, 60_000),
            SpeechSegment(120_000, 180_000),
        ]
        result = plan_chunks(segments, chunk_duration_min=10)
        assert len(result) == 1
        assert result[0].speech_duration_ms == 120_000  # 2 min of speech
        assert result[0].duration_ms == 180_000  # 3 min total span

    def test_large_segment_gets_own_chunk(self):
        # One segment larger than chunk_duration
        segments = [
            SpeechSegment(0, 700_000),       # 11.6 min (> 10 min chunk)
            SpeechSegment(700_000, 800_000),  # 1.6 min
        ]
        result = plan_chunks(segments, chunk_duration_min=10)
        assert len(result) == 2
