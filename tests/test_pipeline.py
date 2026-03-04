"""Tests for the Markdown formatter and pipeline components."""

from src.merge import MergedSegment
from src.output.markdown import MarkdownFormatter, _format_timestamp, _format_duration


class TestFormatTimestamp:
    def test_zero(self):
        assert _format_timestamp(0) == "00:00:00"

    def test_seconds(self):
        assert _format_timestamp(45) == "00:00:45"

    def test_minutes(self):
        assert _format_timestamp(125) == "00:02:05"

    def test_hours(self):
        assert _format_timestamp(3661) == "01:01:01"


class TestFormatDuration:
    def test_zero(self):
        assert _format_duration(0) == "0:00:00"

    def test_ms(self):
        assert _format_duration(90000) == "0:01:30"

    def test_hours(self):
        assert _format_duration(3600000) == "1:00:00"


class TestMarkdownFormatter:
    def test_empty_segments(self):
        fmt = MarkdownFormatter()
        content = fmt.format([], "test.mp3", 60000, 0)
        assert "test.mp3" in content
        assert "No speech detected" in content

    def test_single_segment(self):
        fmt = MarkdownFormatter()
        segments = [
            MergedSegment(start=10.0, end=15.0, speaker="Speaker 1", text="Hello world"),
        ]
        content = fmt.format(segments, "test.mp3", 60000, 5000)
        assert "Speaker 1" in content
        assert "Hello world" in content
        assert "00:00:10" in content
        assert "test.mp3" in content

    def test_multiple_speakers(self):
        fmt = MarkdownFormatter()
        segments = [
            MergedSegment(0.0, 2.0, "Speaker 1", "Good morning"),
            MergedSegment(2.0, 4.0, "Speaker 2", "Hello"),
        ]
        content = fmt.format(segments, "meeting.mp3", 120000, 4000)
        assert "Speaker 1" in content
        assert "Speaker 2" in content
        assert "2 detected" in content

    def test_silence_gap_marker(self):
        fmt = MarkdownFormatter()
        segments = [
            MergedSegment(0.0, 2.0, "Speaker 1", "Before silence"),
            MergedSegment(120.0, 122.0, "Speaker 1", "After silence"),
        ]
        content = fmt.format(segments, "test.mp3", 180000, 4000)
        assert "[silence:" in content

    def test_header_contains_metadata(self):
        fmt = MarkdownFormatter()
        segments = [MergedSegment(0.0, 1.0, "Speaker 1", "test")]
        content = fmt.format(segments, "rec.mp3", 3600000, 1800000)
        assert "rec.mp3" in content
        assert "1:00:00" in content  # total duration
        assert "0:30:00" in content  # speech duration
