"""Speaker diarization using pyannote.audio pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.diarize import DiarizationSegment

logger = logging.getLogger(__name__)


class SpeakerDiarizer:
    """Wraps pyannote.audio for speaker diarization.

    The pipeline is loaded once and reused across multiple chunks.
    Requires a HuggingFace auth token with access to pyannote models.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize diarizer with configuration.

        Args:
            config: Diarization config with use_auth_token, min_speakers, max_speakers.

        Raises:
            ValueError: If HuggingFace token is not configured.
        """
        from pyannote.audio import Pipeline

        auth_token = config.get("use_auth_token", "")
        if not auth_token:
            raise ValueError(
                "HuggingFace auth token is required for pyannote.audio.\n"
                "Set 'diarization.use_auth_token' in config or use environment variable.\n"
                "Get your token at: https://huggingface.co/settings/tokens\n"
                "Accept model terms at: https://huggingface.co/pyannote/speaker-diarization-3.1"
            )

        self.min_speakers = config.get("min_speakers")
        self.max_speakers = config.get("max_speakers")

        logger.info("Loading pyannote speaker diarization pipeline...")
        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=auth_token,
        )

    def diarize_chunk(self, audio_path: str | Path) -> list[DiarizationSegment]:
        """Run speaker diarization on an audio chunk.

        Args:
            audio_path: Path to audio file (WAV format, 16kHz mono recommended).

        Returns:
            List of DiarizationSegment with speaker labels.
        """
        params = {}
        if self.min_speakers is not None:
            params["min_speakers"] = self.min_speakers
        if self.max_speakers is not None:
            params["max_speakers"] = self.max_speakers

        result = self.pipeline(str(audio_path), **params)

        # pyannote-audio v4 returns DiarizeOutput; v3 returns Annotation directly
        diarization = getattr(result, "speaker_diarization", result)

        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append(DiarizationSegment(
                start=turn.start,
                end=turn.end,
                speaker_label=speaker,
            ))

        return segments
