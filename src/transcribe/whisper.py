"""Faster-whisper wrapper for speech-to-text transcription."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.transcribe import TranscriptSegment

logger = logging.getLogger(__name__)


class WhisperTranscriber:
    """Wraps faster-whisper for CPU-optimized transcription.

    The model is loaded once and reused across multiple chunks.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize transcriber with configuration.

        Args:
            config: Whisper configuration dict with model_size, compute_type,
                    cpu_threads, language, beam_size.
        """
        from faster_whisper import WhisperModel

        self.model_size = config.get("model_size", "small")
        self.language = config.get("language", "ja")
        self.beam_size = config.get("beam_size", 5)

        compute_type = config.get("compute_type", "int8")
        cpu_threads = config.get("cpu_threads", 4)

        logger.info(
            "Loading Whisper model: %s (compute_type=%s, threads=%d)",
            self.model_size, compute_type, cpu_threads,
        )

        self.model = WhisperModel(
            self.model_size,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[TranscriptSegment]:
        """Transcribe an audio chunk.

        Args:
            audio: Float32 numpy array of audio samples.
            sample_rate: Sample rate of the audio (default: 16000).

        Returns:
            List of TranscriptSegment with timestamps relative to chunk start.
        """
        if len(audio) == 0:
            return []

        segments_iter, info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=True,
        )

        logger.info(
            "Detected language: %s (probability: %.2f)",
            info.language, info.language_probability,
        )

        results = []
        for segment in segments_iter:
            text = segment.text.strip()
            if text:
                results.append(TranscriptSegment(
                    start=segment.start,
                    end=segment.end,
                    text=text,
                ))

        return results
