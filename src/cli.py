"""CLI interface for meeting transcriber."""

from __future__ import annotations

import argparse
import sys

import yaml

from src.config import load_config, apply_cli_overrides


def _add_process_parser(subparsers: argparse._SubParsersAction) -> None:
    proc = subparsers.add_parser("process", help="Transcribe a single audio file")
    proc.add_argument("input", help="Path to MP3 file")
    proc.add_argument("--output", "-o", help="Output markdown path")
    proc.add_argument("--config", "-c", default=None, help="Path to config YAML file")
    proc.add_argument("--language", "-l", default=None, help="Language code (default: ja)")
    proc.add_argument(
        "--model-size",
        choices=["tiny", "base", "small", "medium"],
        default=None,
        help="Whisper model size",
    )
    proc.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    proc.add_argument("--dry-run", action="store_true", help="Run silence detection only")
    proc.add_argument("--verbose", "-v", action="store_true", help="Verbose output")


def _add_process_dir_parser(subparsers: argparse._SubParsersAction) -> None:
    batch = subparsers.add_parser("process-dir", help="Batch process all MP3 files in a directory")
    batch.add_argument("input_dir", help="Directory containing MP3 files")
    batch.add_argument("--output-dir", "-o", help="Output directory for transcripts")
    batch.add_argument("--config", "-c", default=None, help="Path to config YAML file")
    batch.add_argument("--language", "-l", default=None, help="Language code (default: ja)")
    batch.add_argument(
        "--model-size",
        choices=["tiny", "base", "small", "medium"],
        default=None,
        help="Whisper model size",
    )
    batch.add_argument("--verbose", "-v", action="store_true", help="Verbose output")


def _add_show_config_parser(subparsers: argparse._SubParsersAction) -> None:
    cfg = subparsers.add_parser("show-config", help="Show current configuration")
    cfg.add_argument("--config", "-c", default=None, help="Path to config YAML file")


def _handle_process(args: argparse.Namespace) -> None:
    import logging
    from pathlib import Path
    from src.pipeline import TranscriptionPipeline

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    config = load_config(args.config)
    config = apply_cli_overrides(config, language=args.language, model_size=args.model_size)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    pipeline = TranscriptionPipeline(config)

    if args.dry_run:
        pipeline.run_dry(input_path)
        return

    pipeline.run(input_path, output_path=args.output, resume=args.resume)


def _handle_process_dir(args: argparse.Namespace) -> None:
    import logging
    from pathlib import Path
    from src.pipeline import TranscriptionPipeline

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    config = load_config(args.config)
    config = apply_cli_overrides(config, language=args.language, model_size=args.model_size)

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"Error: Directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    mp3_files = sorted(input_dir.glob("*.mp3"))
    if not mp3_files:
        print(f"No MP3 files found in: {input_dir}")
        return

    output_dir = Path(args.output_dir) if args.output_dir else input_dir
    pipeline = TranscriptionPipeline(config)

    for mp3_file in mp3_files:
        output_path = output_dir / mp3_file.with_suffix(".md").name
        print(f"\n{'='*60}")
        print(f"Processing: {mp3_file.name}")
        print(f"{'='*60}")
        try:
            pipeline.run(mp3_file, output_path=output_path)
        except Exception as e:
            print(f"Error processing {mp3_file.name}: {e}", file=sys.stderr)
            continue


def _handle_show_config(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    print(yaml.dump(config, default_flow_style=False, allow_unicode=True))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="meeting-transcriber",
        description="MP3 audio transcription with speaker diarization",
    )
    subparsers = parser.add_subparsers(dest="command")

    _add_process_parser(subparsers)
    _add_process_dir_parser(subparsers)
    _add_show_config_parser(subparsers)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    handlers = {
        "process": _handle_process,
        "process-dir": _handle_process_dir,
        "show-config": _handle_show_config,
    }
    handlers[args.command](args)
