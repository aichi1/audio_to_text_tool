"""Markdown output formatter for transcription results."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from src.merge import MergedSegment


def _format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    total = int(seconds)
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_duration(ms: int) -> str:
    """Format milliseconds as H:MM:SS."""
    total_s = ms // 1000
    hours = total_s // 3600
    minutes = (total_s % 3600) // 60
    secs = total_s % 60
    return f"{hours}:{minutes:02d}:{secs:02d}"


class MarkdownFormatter:
    """Format merged transcription segments as Markdown."""

    def format(
        self,
        segments: list[MergedSegment],
        source_name: str,
        total_duration_ms: int,
        speech_duration_ms: int,
    ) -> str:
        """Format segments into a Markdown string.

        Groups consecutive segments by speaker. Inserts silence markers
        when gap between segments exceeds 30 seconds.

        Args:
            segments: Merged segments with speaker labels and timestamps.
            source_name: Original audio file name.
            total_duration_ms: Total audio duration in milliseconds.
            speech_duration_ms: Total speech duration in milliseconds.

        Returns:
            Formatted Markdown string.
        """
        # Count unique speakers
        speakers = set(s.speaker for s in segments if s.speaker != "Unknown")
        speaker_count = len(speakers)

        # Header
        lines = [
            f"# Transcript - {date.today().isoformat()}",
            "",
            f"**Source:** {source_name}",
            f"**Duration:** {_format_duration(total_duration_ms)} "
            f"(speech: {_format_duration(speech_duration_ms)})",
            f"**Speakers:** {speaker_count} detected",
            "",
            "---",
            "",
        ]

        if not segments:
            lines.append("*No speech detected.*")
            return "\n".join(lines)

        # Group and format segments
        i = 0
        while i < len(segments):
            seg = segments[i]

            # Check for silence gap from previous segment
            if i > 0:
                gap_s = seg.start - segments[i - 1].end
                if gap_s > 30:
                    gap_min = int(gap_s) // 60
                    gap_sec = int(gap_s) % 60
                    if gap_min > 0:
                        lines.append(f"[silence: {gap_min}m {gap_sec}s]")
                    else:
                        lines.append(f"[silence: {gap_sec}s]")
                    lines.append("")

            # Find range of consecutive segments (for section header)
            section_start = seg.start
            section_end = seg.end

            # Collect segments until a significant gap
            section_segments = []
            j = i
            while j < len(segments):
                if j > i and segments[j].start - segments[j - 1].end > 30:
                    break
                section_end = segments[j].end
                section_segments.append(segments[j])
                j += 1

            # Section header
            lines.append(
                f"## {_format_timestamp(section_start)} - {_format_timestamp(section_end)}"
            )
            lines.append("")

            # Group consecutive same-speaker segments into paragraphs
            for seg in section_segments:
                lines.append(f"**{seg.speaker}:** {seg.text}")
                lines.append("")

            i = j

        return "\n".join(lines)

    def write(self, content: str, output_path: str | Path) -> None:
        """Write Markdown content to file.

        Args:
            content: Markdown string.
            output_path: Output file path.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
