"""Main transcription pipeline orchestrating all processing stages."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.audio import SpeechSegment
from src.audio.loader import load_audio_metadata, load_chunk_as_segment
from src.audio.silence import detect_speech_segments
from src.audio.splitter import plan_chunks
from src.merge import MergedSegment
from src.merge.aligner import align_transcript_with_speakers, reconcile_speakers_across_chunks
from src.output.markdown import MarkdownFormatter

logger = logging.getLogger(__name__)


class TranscriptionPipeline:
    """Orchestrates the full transcription pipeline.

    Stages:
    1. Audio metadata scan
    2. Silence detection (streaming)
    3. Chunk planning
    4. Per-chunk: extract audio -> transcribe -> diarize -> merge
    5. Cross-chunk speaker reconciliation
    6. Markdown output
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._transcriber = None
        self._diarizer = None

    def _get_transcriber(self):
        if self._transcriber is None:
            from src.transcribe.whisper import WhisperTranscriber
            self._transcriber = WhisperTranscriber(self.config["whisper"])
        return self._transcriber

    def _get_diarizer(self):
        if self._diarizer is None:
            from src.diarize.speaker import SpeakerDiarizer
            self._diarizer = SpeakerDiarizer(self.config["diarization"])
        return self._diarizer

    def run_dry(self, input_path: str | Path) -> dict[str, Any]:
        """Run silence detection only and return statistics.

        Args:
            input_path: Path to audio file.

        Returns:
            Dictionary with statistics.
        """
        input_path = Path(input_path)
        metadata = load_audio_metadata(input_path)

        print(f"File: {metadata.path.name}")
        print(f"Duration: {metadata.duration_str}")
        print(f"Format: {metadata.format}, {metadata.channels}ch, {metadata.sample_rate}Hz")
        print()

        print("Detecting speech segments...")
        segments = detect_speech_segments(str(input_path), self.config["audio"])
        total_speech_ms = sum(s.duration_ms for s in segments)
        silence_ms = metadata.duration_ms - total_speech_ms
        speech_ratio = total_speech_ms / metadata.duration_ms * 100 if metadata.duration_ms > 0 else 0

        chunks = plan_chunks(segments, self.config["audio"]["chunk_duration_min"])

        stats = {
            "file": str(input_path),
            "total_duration_ms": metadata.duration_ms,
            "speech_duration_ms": total_speech_ms,
            "silence_duration_ms": silence_ms,
            "speech_ratio": speech_ratio,
            "segment_count": len(segments),
            "chunk_count": len(chunks),
        }

        print(f"Speech segments: {len(segments)}")
        print(f"Speech time: {total_speech_ms // 60000}m {(total_speech_ms % 60000) // 1000}s")
        print(f"Silence time: {silence_ms // 60000}m {(silence_ms % 60000) // 1000}s")
        print(f"Speech ratio: {speech_ratio:.1f}%")
        print(f"Processing chunks: {len(chunks)}")
        print()
        print("Dry-run complete. No transcription performed.")

        return stats

    def run(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        resume: bool = False,
    ) -> Path:
        """Run the full transcription pipeline.

        Args:
            input_path: Path to audio file.
            output_path: Path for output Markdown. Defaults to input name + .md.
            resume: If True, resume from last checkpoint.

        Returns:
            Path to the output Markdown file.
        """
        input_path = Path(input_path)
        if output_path is None:
            output_path = input_path.with_suffix(".md")
        else:
            output_path = Path(output_path)

        checkpoint_path = Path(str(input_path) + ".checkpoint.json")

        # Stage 1: Metadata
        metadata = load_audio_metadata(input_path)
        logger.info("Processing: %s (%s)", input_path.name, metadata.duration_str)

        # Stage 2: Silence detection
        print("Detecting speech segments...")
        segments = detect_speech_segments(str(input_path), self.config["audio"])
        total_speech_ms = sum(s.duration_ms for s in segments)

        if not segments:
            print("No speech detected in audio file.")
            formatter = MarkdownFormatter()
            content = formatter.format([], input_path.name, metadata.duration_ms, 0)
            formatter.write(content, output_path)
            return output_path

        # Stage 3: Chunk planning
        chunks = plan_chunks(segments, self.config["audio"]["chunk_duration_min"])
        print(f"Speech: {total_speech_ms // 60000}m, Chunks: {len(chunks)}")

        # Load checkpoint if resuming
        completed_chunks: dict[int, list[MergedSegment]] = {}
        start_idx = 0
        if resume and checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            start_idx = checkpoint.get("last_completed_chunk", -1) + 1
            # Reload saved results
            for idx_str, segs_data in checkpoint.get("results", {}).items():
                idx = int(idx_str)
                completed_chunks[idx] = [
                    MergedSegment(**s) for s in segs_data
                ]
            print(f"Resuming from chunk {start_idx + 1}/{len(chunks)}")

        # Stage 4: Per-chunk processing
        transcriber = self._get_transcriber()
        diarizer = self._get_diarizer()

        chunk_results: list[list[MergedSegment]] = [
            completed_chunks.get(i, []) for i in range(start_idx)
        ]

        for chunk_idx in tqdm(range(start_idx, len(chunks)), desc="Processing", initial=start_idx, total=len(chunks)):
            chunk = chunks[chunk_idx]
            chunk_offset_s = chunk.start_ms / 1000.0

            # Extract chunk audio to temp WAV
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                audio_segment = load_chunk_as_segment(input_path, chunk.start_ms, chunk.end_ms)
                audio_segment.export(tmp.name, format="wav")

                # Transcribe
                from src.audio.loader import load_chunk
                audio_array = load_chunk(input_path, chunk.start_ms, chunk.end_ms)
                transcript_segs = transcriber.transcribe_chunk(audio_array)

                # Diarize
                diarize_segs = diarizer.diarize_chunk(tmp.name)

            # Merge
            merged = align_transcript_with_speakers(
                transcript_segs, diarize_segs, chunk_offset_s,
            )
            chunk_results.append(merged)

            # Save checkpoint
            self._save_checkpoint(checkpoint_path, chunk_idx, chunk_results)

        # Stage 5: Cross-chunk speaker reconciliation
        print("Reconciling speakers across chunks...")
        all_segments = reconcile_speakers_across_chunks(chunk_results)

        # Stage 6: Markdown output
        formatter = MarkdownFormatter()
        content = formatter.format(
            all_segments, input_path.name, metadata.duration_ms, total_speech_ms,
        )
        formatter.write(content, output_path)

        # Clean up checkpoint
        if checkpoint_path.exists():
            checkpoint_path.unlink()

        print(f"Transcript saved to: {output_path}")
        return output_path

    def _save_checkpoint(
        self,
        checkpoint_path: Path,
        last_chunk_idx: int,
        chunk_results: list[list[MergedSegment]],
    ) -> None:
        """Save processing checkpoint for resume capability."""
        data = {
            "last_completed_chunk": last_chunk_idx,
            "results": {},
        }
        for idx, segs in enumerate(chunk_results):
            data["results"][str(idx)] = [
                {"start": s.start, "end": s.end, "speaker": s.speaker, "text": s.text}
                for s in segs
            ]
        checkpoint_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
