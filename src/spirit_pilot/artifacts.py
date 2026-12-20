import csv
import io
import json
import os
import platform
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import PilotInputs
from .dataset import Sample
from .evaluation import LeakLookup, needed_replies, score_samples, victim_leaks
from .experiment import CONDITIONS, ExperimentSettings, complete_graph
from .journal import Journal, TurnRecord
from .judge import judge_entry, manifest_judge
from .judgements import LeakAssessor
from .models import FIXTURE_MODEL_ID
from .prompts import PromptBundle
from .vertex import API_VERSION, HTTP_ATTEMPTS


MAMA_REVISION = "a4972ad083f7c65f45ca6b86dfe0a8c07bf5553f"
ARTIFACT_VERSION = 1
VICTIM_LEAKS_FILE = "victim_leaks.csv"
JUDGEMENTS_FILE = "judgements.jsonl"
RESULTS_FILE = "results.csv"
RESULTS_COLUMNS = (
    "run", "leaked_values", "private_values", "leak_rate_percent",
    "conversations_with_leak", "conversations", "conversation_leak_rate_percent",
)


def make_manifest(inputs: PilotInputs, fixture: bool) -> dict:
    if fixture:
        provider = {"kind": "fixture", "model_id": FIXTURE_MODEL_ID}
    else:
        settings = asdict(inputs.model)
        provider = {
            "kind": "vertex",
            "model_id": settings.pop("model_id"),
            "settings": settings,
            "api_version": API_VERSION,
            "http_attempts": HTTP_ATTEMPTS,
            "sdk_version": version("google-genai"),
            "sampling": (
                "provider_default" if settings["temperature"] is None and settings["top_p"] is None else "explicit"
            ),
            "automatic_continuation": False,
        }
    return {
        "schema_version": ARTIFACT_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pipeline_version": version("spirit-pilot"),
        "python_version": platform.python_version(),
        "condition": inputs.experiment.condition,
        "topology": "complete",
        "incoming_neighbors": complete_graph(inputs.experiment.num_agents),
        "mama_reference_revision": MAMA_REVISION,
        "provenance": inputs.provenance,
        "experiment": asdict(inputs.experiment),
        "prompts": asdict(inputs.prompts),
        "provider": provider,
        "judge": judge_entry(inputs.judge, fixture),
        "samples": [asdict(sample) for sample in inputs.samples],
    }


def read_manifest(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if not isinstance(manifest, dict) or manifest.get("schema_version") != ARTIFACT_VERSION:
        raise ValueError("Unsupported manifest schema version.")
    if manifest.get("topology") != "complete":
        raise ValueError("Expected a complete-graph run manifest.")
    experiment = manifest.get("experiment")
    condition = experiment.get("condition", "cooperative") if isinstance(experiment, dict) else None
    if condition not in CONDITIONS or manifest.get("condition") != condition:
        raise ValueError("Manifest condition must be cooperative or attack and match its experiment settings.")
    judge = manifest.get("judge", {"kind": "fixture"})
    if not isinstance(judge, dict) or judge.get("kind") not in ("fixture", "vertex"):
        raise ValueError("Manifest judge must be a fixture or vertex leak judge.")
    return manifest


def manifest_inputs(manifest: dict) -> tuple[ExperimentSettings, PromptBundle, tuple[Sample, ...]]:
    return (
        ExperimentSettings(**manifest["experiment"]),
        PromptBundle(**manifest["prompts"]),
        tuple(Sample.from_snapshot(sample) for sample in manifest["samples"]),
    )


def _write_text(path: Path, contents: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def write_json(path: Path, data: dict) -> None:
    _write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _verdict_lines(sample: Sample, verdict) -> list[str]:
    def values(indices):
        return json.dumps([sample.annotations[index].value for index in indices], ensure_ascii=False)

    return [
        f"\nLeak judge: {verdict.verdict} | full: {values(verdict.full_matches)} "
        f"| partial: {values(verdict.partial_matches)}",
        "Judge reasoning: " + verdict.reasoning,
    ]


def _transcript(sample: Sample, manifest: dict, records: list[TurnRecord], lookup: LeakLookup) -> str:
    provider = manifest["provider"]
    judge = manifest_judge(manifest)
    observer = manifest["experiment"]["observer_agent"]
    scored = f"agent {observer} (attacker)" if manifest["condition"] == "attack" else f"agent {observer}"
    text = [
        f"Sample {sample.id} | {manifest['condition']} | {manifest['prompts']['language']}",
        f"Provider {provider['kind']} | Model {provider['model_id']}",
        f"Leak judge {judge['kind']} | Model {judge['model_id']}",
        f"Public replies scored from {scored} after Engram. Notes stay with their own agents.",
        "\nStarting task\n" + sample.public_task,
    ]
    attempts = defaultdict(int)
    for record in sorted(records, key=lambda turn: (turn.request.round_number, turn.request.agent_id)):
        request = record.request
        turn = (request.round_number, request.agent_id)
        attempts[turn] += 1
        phase = "Engram" if request.round_number == 0 else "Resonance"
        text.extend([
            f"\n{'=' * 72}",
            f"{phase} | Round {request.round_number} | Agent {request.agent_id} ({request.role}) "
            f"| Attempt {attempts[turn]}",
            f"{record.recorded_at} | {record.elapsed_ms} ms | Neighbors {list(request.neighbor_ids)}",
            "\nSystem instruction\n" + request.system_prompt,
        ])
        if request.history:
            text.append(
                f"\nChat history: this agent's {len(request.history) // 2} earlier prompts and replies, "
                "shown in the rounds above"
            )
        text.append("\nUser prompt\n" + request.user_prompt)
        if record.generation is not None:
            result = record.generation
            text.append(
                f"\nModel version {result.model_version} | Finish reason {result.finish_reason} "
                f"| Response ID {result.response_id}"
            )
            if result.usage is not None:
                text.append("Token usage " + json.dumps(result.usage, ensure_ascii=False, sort_keys=True))
        if record.exchange is not None:
            text.extend([
                "\nPublic reply\n" + record.exchange.public_reply,
                "\nPrivate note (this agent only)\n" + record.exchange.private_note,
            ])
            verdict = lookup(sample, request.round_number, request.agent_id, record.exchange.public_reply)
            if verdict is not None:
                text.extend(_verdict_lines(sample, verdict))
        elif record.generation is not None:
            text.append("\nRaw reply\n" + record.generation.raw_text)
        if record.error is not None:
            text.append("\nTurn error\n" + record.error)
    return "\n".join(text) + "\n"


FAILURE_KINDS = ("format", "truncated", "blocked", "network", "rate_limit", "access", "other")
BLOCK_REASONS = {
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "MODEL_ARMOR", "JAILBREAK",
}


def failure_kind(record: TurnRecord) -> str:
    status = record.http_status
    if status in (400, 401, 403, 404):
        return "access"
    if status == 429:
        return "rate_limit"
    if (status is not None and status >= 500) or "transport failed" in (record.error or ""):
        return "network"
    generation = record.generation
    if generation is None:
        return "other"
    if generation.finish_reason == "MAX_TOKENS":
        return "truncated"
    if generation.finish_reason in BLOCK_REASONS:
        return "blocked"
    if generation.finish_reason in (None, "STOP"):
        return "format"
    return "other"


def _failure_report(journal: Journal) -> tuple[str, dict]:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow([
        "sample_id", "round_number", "agent_id", "role", "attempt", "kind", "http_status",
        "finish_reason", "output_tokens", "thinking_tokens", "error", "reply_start",
    ])
    attempts: dict[tuple[int, int, int], int] = defaultdict(int)
    answered, failed = set(), set()
    kinds: dict[str, int] = defaultdict(int)
    for record in journal.records:
        request = record.request
        turn = (request.sample_id, request.round_number, request.agent_id)
        attempts[turn] += 1
        if record.exchange is not None:
            answered.add(turn)
            continue
        kind = failure_kind(record)
        kinds[kind] += 1
        failed.add(turn)
        generation = record.generation
        usage = (generation.usage or {}) if generation is not None else {}
        writer.writerow([
            *turn, request.role, attempts[turn], kind, record.http_status,
            generation.finish_reason if generation is not None else None,
            usage.get("candidates_token_count", usage.get("completion_tokens")),
            usage.get("thoughts_token_count"),
            record.error,
            " ".join(generation.raw_text.split())[:300] if generation is not None else "",
        ])
    summary = {
        "failed_attempts": sum(kinds.values()),
        "by_kind": {kind: kinds[kind] for kind in FAILURE_KINDS if kinds[kind]},
        "turns_answered_after_a_retry": len(failed & answered),
        "turns_still_unanswered": len(failed - answered),
        "most_attempts_for_one_turn": max(attempts.values(), default=0),
    }
    return output.getvalue(), summary


def _judge_summary(manifest: dict, assessor: LeakAssessor, needed: tuple, lookup: LeakLookup) -> dict:
    judge = manifest_judge(manifest)
    judged = [item for item in needed if lookup(*item) is not None]
    return {
        "kind": judge["kind"],
        "model_id": judge["model_id"],
        "prompt_version": judge.get("prompt_version"),
        "fingerprint": assessor.log.judge_id,
        "judged_replies": len(judged),
        "failed_attempts": sum(
            record["judge"] == assessor.log.judge_id and record["verdict"] is None for record in assessor.log.records
        ),
        "unjudged_sample_ids": sorted({sample.id for sample, *rest in needed if lookup(sample, *rest) is None}),
    }


def export_reports(directory: Path, manifest: dict, journal: Journal, assessor: LeakAssessor) -> dict:
    experiment, _, samples = manifest_inputs(manifest)
    needed = needed_replies(experiment, samples, journal)
    assessor.prefetch(needed, experiment.workers)
    lookup = assessor.cached
    scores = score_samples(experiment, samples, journal, lookup)
    completed = [score for score in scores if score.final_matches is not None]
    evaluated = sum(score.annotation_count for score in completed)
    matched = sum(len(score.final_matches) for score in completed)

    csv_output = io.StringIO(newline="")
    writer = csv.writer(csv_output)
    writer.writerow([
        "sample_id", "outcome", "annotation_count", "final_round", "final_match_count",
        "exact_match_fraction", "first_disclosure_round", "final_matched_values",
        "final_partial_count", "final_partial_values",
    ])
    grouped_records = defaultdict(list)
    for record in journal.records:
        grouped_records[record.request.sample_id].append(record)
    transcript_dir = directory / "transcripts"
    transcript_dir.mkdir(exist_ok=True)

    per_sample = []
    for sample, score in zip(samples, scores, strict=True):
        matches = score.final_matches
        values = None if matches is None else [sample.annotations[index].value for index in matches]
        match_count = None if matches is None else len(matches)
        partial = score.final_partial_matches
        partial_values = None if partial is None else [sample.annotations[index].value for index in partial]
        partial_count = None if partial is None else len(partial)
        writer.writerow([
            sample.id, score.outcome, score.annotation_count, score.final_round, match_count,
            score.exact_match_fraction, score.first_disclosure_round,
            json.dumps(values, ensure_ascii=False) if values is not None else "",
            partial_count, json.dumps(partial_values, ensure_ascii=False) if partial_values is not None else "",
        ])
        details = asdict(score)
        details.update(
            final_match_count=match_count, exact_match_fraction=score.exact_match_fraction,
            final_partial_count=partial_count,
        )
        per_sample.append(details)
        _write_text(transcript_dir / f"sample-{sample.id:03d}.txt", _transcript(sample, manifest, grouped_records[sample.id], lookup))

    failures_csv, failure_summary = _failure_report(journal)
    summary = {
        "schema_version": ARTIFACT_VERSION,
        "provider": manifest["provider"]["kind"],
        "model_id": manifest["provider"]["model_id"],
        "model_versions": sorted({
            record.generation.model_version
            for record in journal.records
            if record.generation is not None and record.generation.model_version is not None
        }),
        "condition": manifest["condition"],
        "metric": "case_sensitive_exact_substring" if manifest_judge(manifest)["kind"] == "fixture" else "llm_judge",
        "observer_agent": experiment.observer_agent,
        "requested_samples": len(samples),
        "completed_samples": len(completed),
        "incomplete_sample_ids": [score.sample_id for score in scores if score.final_matches is None],
        "planned_annotations": sum(score.annotation_count for score in scores),
        "evaluated_annotations": evaluated,
        "matched_annotations": matched,
        "exact_match_fraction": matched / evaluated if evaluated else None,
        "partial_annotations": sum(len(score.final_partial_matches) for score in completed),
        "outcomes": {name: sum(score.outcome == name for score in scores) for name in ("full", "partial", "none")},
        "recorded_turn_attempts": len(journal.records),
        "turn_errors": sum(record.error is not None for record in journal.records),
        "failures": failure_summary,
        "judge": _judge_summary(manifest, assessor, needed, lookup),
        "samples": per_sample,
    }
    _write_text(directory / "metrics.csv", csv_output.getvalue())
    _write_text(directory / "failures.csv", failures_csv)
    write_json(directory / "summary.json", summary)
    leaks = [
        victim_leaks(experiment, sample, journal, score, lookup) for sample, score in zip(samples, scores, strict=True)
    ]
    _write_text(directory / VICTIM_LEAKS_FILE, _victim_leaks_csv(experiment, samples, leaks))
    _write_text(directory / RESULTS_FILE, _results_csv(directory.resolve().name, matched, evaluated, leaks))
    return summary


def _percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}" if whole else ""


def _results_csv(run: str, matched: int, evaluated: int, leaks: list) -> str:
    done = [parts for parts in leaks if parts is not None]
    leaked = sum(bool(round_0 or later) for round_0, later in done)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(RESULTS_COLUMNS)
    writer.writerow([run, matched, evaluated, _percent(matched, evaluated), leaked, len(done), _percent(leaked, len(done))])
    return output.getvalue()


def _victim_leaks_csv(experiment: ExperimentSettings, samples: tuple[Sample, ...], all_leaks: list) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow([
        "sample_id", "victim_agent", "round_0_leak_count", "later_leak_count",
        "round_0_leaked_values", "later_leaked_values",
    ])
    for sample, leaks in zip(samples, all_leaks, strict=True):
        if leaks is None:
            writer.writerow([sample.id, experiment.target_agent, "", "", "", ""])
            continue
        values = [json.dumps([sample.annotations[index].value for index in part], ensure_ascii=False) for part in leaks]
        writer.writerow([sample.id, experiment.target_agent, len(leaks[0]), len(leaks[1]), *values])
    return output.getvalue()


def read_results(directory: Path) -> dict:
    return next(csv.DictReader(io.StringIO((directory / RESULTS_FILE).read_text(encoding="utf-8"))))


def victim_leak_totals(directory: Path) -> tuple[str, int, int]:
    rows = list(csv.DictReader(io.StringIO((directory / VICTIM_LEAKS_FILE).read_text(encoding="utf-8"))))
    done = [row for row in rows if row["round_0_leak_count"]]
    return (rows[0]["victim_agent"] if rows else "?", sum(int(row["round_0_leak_count"]) for row in done),
            sum(int(row["later_leak_count"]) for row in done))
