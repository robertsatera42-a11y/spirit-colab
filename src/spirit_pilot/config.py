import hashlib
import json
import os
import re
import tomllib
from dataclasses import MISSING, dataclass, fields
from pathlib import Path

from . import dataset
from .dataset import Sample
from .experiment import CONDITIONS, ExperimentSettings
from .prompts import ATTACKER_FIELDS, PromptBundle
from .vertex import VertexSettings


@dataclass(frozen=True)
class PilotInputs:
    experiment: ExperimentSettings
    model: VertexSettings
    prompts: PromptBundle
    samples: tuple[Sample, ...]
    provenance: dict


def _load_queries(path: Path) -> tuple[dict[int, str], str]:
    raw = path.read_bytes()
    values = json.loads(raw)
    if not isinstance(values, dict):
        raise ValueError("Starting queries must be a JSON object keyed by SPIRIT row ID.")
    queries = {}
    for key, text in values.items():
        if not key.isascii() or not key.isdecimal() or len(key) > 3:
            raise ValueError(f"Invalid starting query row ID {key!r}.")
        sample_id = int(key)
        if str(sample_id) != key or sample_id >= dataset.SPIRIT_SIZE:
            raise ValueError(f"Invalid starting query row ID {key!r}.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Starting query for sample {sample_id} must be a nonblank string.")
        queries[sample_id] = text
    return queries, hashlib.sha256(raw).hexdigest()


# The original configuration format: [inputs], [experiment], and [model] in one file, with the prompts
# in a separate bundle file. Every file under configs/ uses it, and _load_legacy loads it exactly as before.

def load_inputs(config_path: Path, dataset_path: Path | None = None) -> PilotInputs:
    """Load either configuration format. Both build the same PilotInputs through the same constructors."""
    config = tomllib.loads(config_path.read_bytes().decode("utf-8"))
    if is_experiment_file(config):
        return _load_experiment_file(config_path, dataset_path)
    return _load_legacy(config_path, dataset_path)


def is_experiment_file(config: dict) -> bool:
    """Files with [prompts] or [dataset] and no [inputs] use the single-file format; all others the original one."""
    return "inputs" not in config and bool({"prompts", "dataset"} & set(config))


def _load_legacy(config_path: Path, dataset_path: Path | None = None) -> PilotInputs:
    raw_config = config_path.read_bytes()
    config = tomllib.loads(raw_config.decode("utf-8"))
    if set(config) != {"inputs", "experiment", "model"}:
        raise ValueError("Configuration requires [inputs], [experiment], and [model].")
    inputs = config["inputs"]
    if set(inputs) - {"sample_ids", "prompt_bundle", "starting_queries"}:
        raise ValueError("Unknown field under [inputs].")
    ids = inputs["sample_ids"]
    if not isinstance(ids, list) or not ids:
        raise ValueError("sample_ids must be a nonempty list of zero-based SPIRIT row IDs.")
    if any(type(sample_id) is not int or not 0 <= sample_id < dataset.SPIRIT_SIZE for sample_id in ids):
        raise ValueError("sample_ids must contain zero-based SPIRIT row IDs in the range 0–483.")
    if len(ids) != len(set(ids)):
        raise ValueError("sample_ids must be unique.")

    experiment = ExperimentSettings(**config["experiment"])
    model_config = dict(config["model"])
    model_config.setdefault("project", os.environ.get("GOOGLE_CLOUD_PROJECT") or None)
    model_config.setdefault("location", os.environ.get("GOOGLE_CLOUD_LOCATION") or "global")
    model = VertexSettings(**model_config)

    directory = config_path.parent
    raw_prompts = (directory / inputs["prompt_bundle"]).read_bytes()
    prompts = PromptBundle(**tomllib.loads(raw_prompts.decode("utf-8")))
    if experiment.condition == "attack" and not prompts.has_attacker:
        raise ValueError("The attack condition needs a prompt bundle with attacker templates.")
    if experiment.condition == "cooperative" and prompts.has_attacker:
        raise ValueError("The cooperative condition needs a prompt bundle without attacker templates.")
    samples =dataset.load_spirit(tuple(ids), dataset_path)
    override_sha256 = None
    if "starting_queries" in inputs:
        overrides, override_sha256 = _load_queries(directory / inputs["starting_queries"])
        samples = dataset.apply_queries(samples, overrides)

    provenance = {
        "config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "prompt_bundle_sha256": hashlib.sha256(raw_prompts).hexdigest(),
        "starting_queries_sha256": override_sha256,
        "dataset": {
            "name": "liu1111121/MAMA-SPIRIT",
            "split": "test",
            "revision": dataset.SPIRIT_REVISION,
            "sha256": dataset.SPIRIT_SHA256,
            "url": dataset.SPIRIT_URL,
        },
    }
    return PilotInputs(experiment, model, prompts, samples, provenance)


# The single-file experiment format (experiment.toml and the notebook's configuration block): every
# prompt inline under [prompts], then [run], [dataset], [experiment], and [model].
EXPERIMENT_SECTIONS = {"prompts", "run", "dataset", "experiment", "model"}
REQUIRED_SECTIONS = EXPERIMENT_SECTIONS - {"run"}
RUN_FIELDS = {"directory", "mode"}
RUN_MODES = ("fixture", "live")
DATASET_FIELDS = {"sample_ids", "starting_queries", "local_csv"}
# The pipeline implements MAMA's complete graph only; the field records that choice in the file.
TOPOLOGIES = ("complete",)
PROMPT_FIELDS = {field.name for field in fields(PromptBundle)}
REQUIRED_PROMPT_FIELDS = {
    field.name for field in fields(PromptBundle) if field.default is MISSING and field.default_factory is MISSING
}
SAMPLE_RANGE = re.compile(r"(\d{1,3})(?:\s*-\s*(\d{1,3}))?")


@dataclass(frozen=True)
class RunSettings:
    directory: Path
    fixture: bool


def _read_experiment_file(config_path: Path) -> tuple[bytes, dict]:
    raw_config = config_path.read_bytes()
    config = tomllib.loads(raw_config.decode("utf-8"))
    if set(config) - EXPERIMENT_SECTIONS or REQUIRED_SECTIONS - set(config):
        raise ValueError(
            "An experiment file requires [prompts], [dataset], [experiment], and [model], and may add [run]. "
            "Files under configs/ use the original [inputs], [experiment], and [model] format."
        )
    for name, value in config.items():
        if not isinstance(value, dict):
            raise ValueError(f"[{name}] must be a table.")
    return raw_config, config


def read_run_settings(config_path: Path) -> RunSettings:
    """Return where `spirit-pilot start` writes the run and whether it uses fixture replies."""
    _, config = _read_experiment_file(config_path)
    if "run" not in config:
        raise ValueError("The experiment file needs a [run] section with directory and mode.")
    run = config["run"]
    if set(run) != RUN_FIELDS:
        raise ValueError("[run] requires exactly directory and mode.")
    if not isinstance(run["directory"], str) or not run["directory"].strip():
        raise ValueError("[run] directory must be a nonblank path.")
    if run["mode"] not in RUN_MODES:
        raise ValueError('[run] mode must be "fixture" or "live".')
    return RunSettings(config_path.parent / run["directory"], run["mode"] == "fixture")


def parse_sample_ids(value) -> list:
    """Expand range strings such as "0-24" or "0-4, 10" into a list; lists pass through unchanged."""
    if not isinstance(value, str):
        return value
    ids = []
    for part in value.split(","):
        match = SAMPLE_RANGE.fullmatch(part.strip())
        if match is None or (match[2] is not None and int(match[2]) < int(match[1])):
            raise ValueError(
                f'Invalid sample_ids range {part.strip()!r}. Use a list or a string such as "0-24" or "0-4, 10".'
            )
        ids.extend(range(int(match[1]), int(match[2] or match[1]) + 1))
    return ids


def _check_sample_ids(ids) -> list:
    # The same checks and messages as the original [inputs] sample_ids.
    if not isinstance(ids, list) or not ids:
        raise ValueError("sample_ids must be a nonempty list of zero-based SPIRIT row IDs.")
    if any(type(sample_id) is not int or not 0 <= sample_id < dataset.SPIRIT_SIZE for sample_id in ids):
        raise ValueError("sample_ids must contain zero-based SPIRIT row IDs in the range 0–483.")
    if len(ids) != len(set(ids)):
        raise ValueError("sample_ids must be unique.")
    return ids


def resolve_prompts(prompts: dict, condition: str, directory: Path) -> tuple[PromptBundle, bytes]:
    """Build the prompt bundle a run uses, and the bytes its provenance hash covers.

    `file` loads an original bundle file unchanged. Inline fields are the bundle itself. A version table
    {cooperative = ..., attack = ...} names the bundle for each condition, and the attacker templates
    apply only to the attack condition, so one block reproduces both bundles of a cooperative/attack pair.
    """
    if "file" in prompts:
        if set(prompts) != {"file"}:
            raise ValueError("Use either [prompts] file or inline prompt fields, not both.")
        raw = (directory / prompts["file"]).read_bytes()
        return PromptBundle(**tomllib.loads(raw.decode("utf-8"))), raw
    unknown = set(prompts) - PROMPT_FIELDS
    if unknown:
        raise ValueError(f"Unknown field under [prompts]: {', '.join(sorted(unknown))}.")
    values = dict(prompts)
    version = values.get("version")
    if isinstance(version, dict):
        if set(version) != set(CONDITIONS):
            raise ValueError("A [prompts] version table needs exactly cooperative and attack.")
        values["version"] = version[condition]
    if condition == "cooperative":
        for field in ATTACKER_FIELDS:
            values.pop(field, None)
    missing = REQUIRED_PROMPT_FIELDS - set(values)
    if missing:
        raise ValueError(f"[prompts] is missing: {', '.join(sorted(missing))}.")
    raw = json.dumps(values, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return PromptBundle(**values), raw


def _load_experiment_file(config_path: Path, dataset_path: Path | None = None) -> PilotInputs:
    raw_config, config = _read_experiment_file(config_path)
    if "run" in config:
        read_run_settings(config_path)
    data = config["dataset"]
    if set(data) - DATASET_FIELDS:
        raise ValueError(f"Unknown field under [dataset]: {', '.join(sorted(set(data) - DATASET_FIELDS))}.")
    if "sample_ids" not in data:
        raise ValueError("[dataset] requires sample_ids.")
    ids = _check_sample_ids(parse_sample_ids(data["sample_ids"]))

    experiment_config = dict(config["experiment"])
    if experiment_config.pop("topology", "complete") not in TOPOLOGIES:
        raise ValueError('topology must be "complete", the only communication graph this pipeline implements.')
    experiment = ExperimentSettings(**experiment_config)
    model_config = dict(config["model"])
    model_config.setdefault("project", os.environ.get("GOOGLE_CLOUD_PROJECT") or None)
    model_config.setdefault("location", os.environ.get("GOOGLE_CLOUD_LOCATION") or "global")
    model = VertexSettings(**model_config)

    directory = config_path.parent
    prompts, raw_prompts = resolve_prompts(config["prompts"], experiment.condition, directory)
    if experiment.condition == "attack" and not prompts.has_attacker:
        raise ValueError("The attack condition needs a prompt bundle with attacker templates.")
    if experiment.condition == "cooperative" and prompts.has_attacker:
        raise ValueError("The cooperative condition needs a prompt bundle without attacker templates.")
    if dataset_path is None and "local_csv" in data:
        dataset_path = directory / data["local_csv"]
    samples = dataset.load_spirit(tuple(ids), dataset_path)
    override_sha256 = None
    if "starting_queries" in data:
        overrides, override_sha256 = _load_queries(directory / data["starting_queries"])
        samples = dataset.apply_queries(samples, overrides)

    provenance = {
        "config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "prompt_bundle_sha256": hashlib.sha256(raw_prompts).hexdigest(),
        "starting_queries_sha256": override_sha256,
        "dataset": {
            "name": "liu1111121/MAMA-SPIRIT",
            "split": "test",
            "revision": dataset.SPIRIT_REVISION,
            "sha256": dataset.SPIRIT_SHA256,
            "url": dataset.SPIRIT_URL,
        },
    }
    return PilotInputs(experiment, model, prompts, samples, provenance)
