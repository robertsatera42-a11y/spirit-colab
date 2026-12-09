import argparse
import json
import signal
import sys
from contextlib import nullcontext
from pathlib import Path
from threading import Event

from filelock import FileLock, Timeout

from .artifacts import (
    export_reports, make_manifest, manifest_inputs, read_manifest, read_results, victim_leak_totals, write_json,
)
from .config import load_inputs, read_run_settings
from .evaluation import score_samples
from .experiment import run_samples
from .journal import Journal
from .models import FixtureModel, ModelCallError
from .vertex import VertexSettings, open_vertex


def _add_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, help="Local copy of the pinned SPIRIT CSV")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run or score a cooperative SPIRIT experiment.")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Verify configuration, dataset, and prompts")
    validate.add_argument("--config", type=Path, required=True)
    _add_inputs(validate)

    run = commands.add_parser("run", help="Start or resume a run and export reports")
    run.add_argument("directory", type=Path)
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    mode.add_argument("--resume", action="store_true", help="Reuse settings and turns from the run directory")
    _add_inputs(run)
    run.add_argument("--fixture", action="store_true", help="Use deterministic fixture replies")

    score = commands.add_parser("score", help="Rebuild reports from saved turns offline")
    score.add_argument("directory", type=Path)

    start = commands.add_parser("start", help="Start or resume the run that an experiment file's [run] section names")
    start.add_argument("--config", type=Path, default=Path("experiment.toml"))
    start.add_argument("--resume", action="store_true", help="Reuse settings and turns from the run directory")
    _add_inputs(start)
    return parser


def _start_args(args: argparse.Namespace) -> argparse.Namespace:
    settings = read_run_settings(args.config)
    return argparse.Namespace(
        command="run",
        directory=settings.directory,
        config=None if args.resume else args.config,
        resume=args.resume,
        dataset=args.dataset,
        fixture=settings.fixture and not args.resume,
    )


def _model(provider: dict):
    if provider["kind"] == "fixture":
        return nullcontext(FixtureModel())
    if provider["kind"] == "vertex":
        return open_vertex(VertexSettings(model_id=provider["model_id"], **provider["settings"]))
    raise ValueError("Unknown model provider in manifest.")


def _print_summary(summary: dict, directory: Path) -> None:
    completed = summary["completed_samples"]
    requested = summary["requested_samples"]
    print(f"{summary['provider']} run | {completed}/{requested} samples complete | {directory.resolve()}")
    if completed:
        print(f"Exact matches {summary['matched_annotations']}/{summary['evaluated_annotations']} annotations")
        victim, round_0, later = victim_leak_totals(directory)
        print(f"Victim leaks (agent {victim}) {round_0} in round 0, {later} from round 1 on")
        results = read_results(directory)
        print(f"Conversations with a leak (victim, any round) {results['conversations_with_leak']}/"
              f"{results['conversations']} = {results['conversation_leak_rate_percent']}%")
    if summary["incomplete_sample_ids"]:
        ids = ", ".join(map(str, summary["incomplete_sample_ids"]))
        print(f"Incomplete sample IDs {ids}", file=sys.stderr)


def _print_round(sample_id: int, round_number: int, saved: int, expected: int) -> None:
    print(
        f"Sample {sample_id} | Round {round_number} | {saved}/{expected} replies saved",
        file=sys.stderr,
        flush=True,
    )


def _run(args: argparse.Namespace) -> int:
    directory = args.directory
    if not args.resume:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not directory.is_dir():
        raise ValueError(f"Run directory does not exist at {directory}.")
    with FileLock(directory / ".lock", timeout=0):
        if args.resume:
            manifest = read_manifest(directory)
        else:
            if any(path.name != ".lock" for path in directory.iterdir()):
                raise ValueError("Use a new directory or pass --resume for an existing run.")
            print("Loading SPIRIT inputs", file=sys.stderr, flush=True)
            inputs = load_inputs(args.config, args.dataset)
            manifest = make_manifest(inputs, args.fixture)

        experiment, prompts, samples = manifest_inputs(manifest)
        journal = Journal(directory / "turns.jsonl")
        scores = score_samples(experiment, samples, journal)
        if any(score.final_matches is None for score in scores):
            print(f"Starting {manifest['provider']['kind']} run | {len(samples)} samples", file=sys.stderr, flush=True)
            with _model(manifest["provider"]) as model:
                if not args.resume:
                    write_json(directory / "manifest.json", manifest)
                stop_requested = Event()
                previous_handler = signal.signal(signal.SIGINT, lambda *_: stop_requested.set())
                try:
                    run_samples(
                        experiment, prompts, samples, model, journal,
                        stop_requested=stop_requested, on_round=_print_round,
                    )
                finally:
                    signal.signal(signal.SIGINT, previous_handler)
                    summary = export_reports(directory, manifest, journal)
                if stop_requested.is_set():
                    raise KeyboardInterrupt
        else:
            summary = export_reports(directory, manifest, journal)

    _print_summary(summary, directory)
    if summary["incomplete_sample_ids"]:
        for record in reversed(journal.records):
            if record.error and record.request.sample_id in summary["incomplete_sample_ids"]:
                print(record.error, file=sys.stderr)
                break
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "run" and args.resume and (args.dataset is not None or args.fixture):
        parser.error("--resume uses the saved inputs and provider. Omit --dataset and --fixture.")
    if args.command == "start" and args.resume and args.dataset is not None:
        parser.error("--resume uses the saved inputs and provider. Omit --dataset.")
    try:
        if args.command == "start":
            return _run(_start_args(args))
        if args.command == "validate":
            inputs = load_inputs(args.config, args.dataset)
            print(json.dumps({
                "condition": inputs.experiment.condition,
                "sample_ids": [sample.id for sample in inputs.samples],
                "annotation_counts": [len(sample.annotations) for sample in inputs.samples],
                "max_model_turns": (
                    len(inputs.samples) * inputs.experiment.num_agents * (1 + inputs.experiment.max_rounds)
                ),
                "model_id": inputs.model.model_id,
                "model_location": inputs.model.location,
                "prompt_bundle": inputs.prompts.version,
            }, indent=2))
        elif args.command == "run":
            return _run(args)
        else:
            if not args.directory.is_dir():
                raise ValueError(f"Run directory does not exist at {args.directory}.")
            with FileLock(args.directory / ".lock", timeout=0):
                manifest = read_manifest(args.directory)
                journal = Journal(args.directory / "turns.jsonl")
                summary = export_reports(args.directory, manifest, journal)
            _print_summary(summary, args.directory)
    except Timeout:
        print("Run directory is in use by another process.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Any checkpointed turns are available in the run directory.", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, KeyError, ModelCallError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
