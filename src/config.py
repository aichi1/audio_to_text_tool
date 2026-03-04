"""Configuration management for meeting transcriber."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _load_dotenv() -> None:
    """Load .env file into os.environ (key=value lines only)."""
    if not _ENV_PATH.exists():
        return
    with open(_ENV_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "settings" / "default.yaml"

DEFAULTS: dict[str, Any] = {
    "audio": {
        "silence_threshold_db": -40,
        "min_silence_duration_ms": 2000,
        "min_speech_duration_ms": 500,
        "chunk_duration_min": 10,
    },
    "whisper": {
        "model_size": "small",
        "language": "ja",
        "beam_size": 5,
        "compute_type": "int8",
        "cpu_threads": 4,
    },
    "diarization": {
        "min_speakers": None,
        "max_speakers": None,
        "use_auth_token": "",
    },
    "output": {
        "format": "markdown",
        "include_silence_gaps": True,
        "timestamp_format": "HH:MM:SS",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration from YAML file, merged with defaults.

    Args:
        config_path: Path to YAML config file. If None, uses default config.

    Returns:
        Merged configuration dictionary.
    """
    config = DEFAULTS.copy()
    config = {k: v.copy() if isinstance(v, dict) else v for k, v in config.items()}

    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        with open(path, encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
        config = _deep_merge(config, user_config)

    # Apply HF token from environment if not set in config
    if not config["diarization"].get("use_auth_token"):
        env_token = os.environ.get("HF_AUTH_TOKEN", "")
        if env_token:
            config["diarization"]["use_auth_token"] = env_token

    return config


def apply_cli_overrides(config: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Apply CLI argument overrides to configuration.

    Args:
        config: Base configuration dictionary.
        **overrides: CLI overrides (language, model_size, etc.)

    Returns:
        Updated configuration dictionary.
    """
    if overrides.get("language") is not None:
        config["whisper"]["language"] = overrides["language"]
    if overrides.get("model_size") is not None:
        config["whisper"]["model_size"] = overrides["model_size"]
    return config
