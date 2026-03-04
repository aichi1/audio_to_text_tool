"""Tests for whisper transcription module."""

import sys
from unittest.mock import MagicMock
from dataclasses import dataclass

import numpy as np

from src.transcribe import TranscriptSegment


# Mock faster_whisper module since it's not installed in test env
_mock_faster_whisper = MagicMock()
sys.modules["faster_whisper"] = _mock_faster_whisper


@dataclass
class FakeSegment:
    start: float
    end: float
    text: str


@dataclass
class FakeInfo:
    language: str
    language_probability: float


class TestTranscriptSegment:
    def test_fields(self):
        seg = TranscriptSegment(start=1.5, end=3.0, text="hello")
        assert seg.start == 1.5
        assert seg.end == 3.0
        assert seg.text == "hello"


class TestWhisperTranscriber:
    def _make_transcriber(self, config=None):
        # Reset mock before each use
        _mock_faster_whisper.WhisperModel.reset_mock()

        # Reload module to pick up fresh mock
        if "src.transcribe.whisper" in sys.modules:
            del sys.modules["src.transcribe.whisper"]
        from src.transcribe.whisper import WhisperTranscriber

        if config is None:
            config = {"model_size": "small", "language": "ja", "beam_size": 5,
                      "compute_type": "int8", "cpu_threads": 4}
        return WhisperTranscriber(config)

    def test_init_loads_model(self):
        config = {
            "model_size": "small",
            "compute_type": "int8",
            "cpu_threads": 4,
            "language": "ja",
            "beam_size": 5,
        }
        transcriber = self._make_transcriber(config)

        _mock_faster_whisper.WhisperModel.assert_called_once_with(
            "small", device="cpu", compute_type="int8", cpu_threads=4,
        )
        assert transcriber.model_size == "small"
        assert transcriber.language == "ja"

    def test_transcribe_empty_audio(self):
        transcriber = self._make_transcriber({"model_size": "tiny", "language": "ja"})
        result = transcriber.transcribe_chunk(np.array([], dtype=np.float32))
        assert result == []

    def test_transcribe_returns_segments(self):
        transcriber = self._make_transcriber({"model_size": "tiny", "language": "ja"})

        transcriber.model.transcribe.return_value = (
            iter([
                FakeSegment(0.0, 2.5, "おはようございます"),
                FakeSegment(2.5, 5.0, "会議を始めましょう"),
            ]),
            FakeInfo(language="ja", language_probability=0.95),
        )

        audio = np.zeros(16000 * 5, dtype=np.float32)
        result = transcriber.transcribe_chunk(audio)

        assert len(result) == 2
        assert result[0].text == "おはようございます"
        assert result[0].start == 0.0
        assert result[1].text == "会議を始めましょう"
        assert result[1].end == 5.0

    def test_transcribe_skips_empty_text(self):
        transcriber = self._make_transcriber({"model_size": "tiny", "language": "en"})

        transcriber.model.transcribe.return_value = (
            iter([
                FakeSegment(0.0, 1.0, "hello"),
                FakeSegment(1.0, 2.0, "  "),
                FakeSegment(2.0, 3.0, "world"),
            ]),
            FakeInfo(language="en", language_probability=0.9),
        )

        audio = np.zeros(16000 * 3, dtype=np.float32)
        result = transcriber.transcribe_chunk(audio)

        assert len(result) == 2
        assert result[0].text == "hello"
        assert result[1].text == "world"
