"""Check that this repository behaves exactly like the original multilingual-safety pipeline.

Builds one virtual environment with the original code and one with this repository's, on the same Python,
from each one's own hashed requirements.txt, then runs the same scenarios in both and compares every file
they write. Only wall-clock fields (timestamps, elapsed_ms, created_at) and the package version are masked, and
victim_leaks.csv and results.csv, which only this repository writes, are skipped.

    python scripts/parity_check.py --original PATH/TO/multilingual-safety [--work DIR] [--python 3.12]

PATH can be a git checkout (its committed HEAD is used, the checkout is not touched) or a plain folder.
Needs uv and network access to install packages and download the pinned SPIRIT CSV (or pass --dataset).
"""

import argparse
import csv
import difflib
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "tests" / "parity" / "driver.py"
SPIRIT_URL = ("https://huggingface.co/datasets/liu1111121/MAMA-SPIRIT/resolve/"
              "a432ccaf7880ad55efe0dd56e0e974d2769a6c27/data/mama_spirit.csv")
SPIRIT_SHA256 = "aa9cdc27fc878d083aaf7925f71f51cf086fb2a7679af33e8fc61a20c048b0ff"
TIMES = re.compile(r'"(recorded_at|created_at)": "[^"]*"|"elapsed_ms": \d+|"pipeline_version": "[^"]*"')
TRANSCRIPT_TIME = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+\+00:00 \| \d+ ms \|", re.MULTILINE)
CONFIGS = sorted(path.stem for path in (ROOT / "configs").glob("*.toml"))
NEW_ONLY_FILES = {"victim_leaks.csv", "results.csv"}  # extra reports only this repository writes; the shared files must still match


def sh(*command, cwd=None, check=True) -> subprocess.CompletedProcess:
    return subprocess.run([str(part) for part in command], cwd=cwd, capture_output=True, text=True, check=check)


def export_original(original: Path, target: Path) -> str:
    if (original / ".git").exists():
        head = sh("git", "-C", original, "rev-parse", "HEAD").stdout.strip()
        archive = subprocess.run(["git", "-C", str(original), "archive", "HEAD", "--", ".", ":(exclude)runs"],
                                 capture_output=True, check=True).stdout
        target.mkdir(parents=True)
        subprocess.run(["tar", "-x", "-C", str(target)], input=archive, check=True)
        return head
    shutil.copytree(original, target, ignore=shutil.ignore_patterns(".git", ".venv", "runs", "site", "credentials",
                                                                      ".env*", "data", "dist", "__pycache__"))
    return "working tree"


def make_venv(path: Path, source: Path, python: str, notes: list) -> Path:
    sh("uv", "venv", "--quiet", "--python", python, path)
    interpreter = path / "bin" / "python"
    install = ("uv", "pip", "install", "--quiet", "--python", interpreter, "--require-hashes", "-r")
    if sh(*install, source / "requirements.txt", check=False).returncode:
        # The original lock only has Python 3.12 wheels. This repository's lock pins the same versions with
        # 3.13 wheels added, so the original code can still be compared on Colab's Python.
        sh(*install, ROOT / "requirements.txt")
        notes.append(f"{source.name}: its requirements.txt does not install on Python {python}; "
                     "used this repository's requirements.txt (identical package versions)")
    sh("uv", "pip", "install", "--quiet", "--python", interpreter, "--no-deps", source)
    return interpreter


def normalized(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    text = TRANSCRIPT_TIME.sub("<time> |", TIMES.sub(lambda match: f'"{match[0].split(chr(34))[1]}": "<masked>"', text))
    if path.name in ("turns.jsonl",):
        return "\n".join(sorted(text.splitlines()))  # worker threads append in completion order
    if path.name == "failures.csv":
        header, *rows = text.splitlines()
        return "\n".join([header, *sorted(rows)])
    return text


def compare_dirs(left: Path, right: Path, ignore: set[str] = frozenset()) -> list[str]:
    problems = []
    skipped = {".lock", *NEW_ONLY_FILES}
    files = {p.relative_to(left) for p in left.rglob("*") if p.is_file() and p.name not in skipped}
    other = {p.relative_to(right) for p in right.rglob("*") if p.is_file() and p.name not in skipped}
    for missing in sorted(files ^ other):
        problems.append(f"{missing}: only in one implementation")
    for name in sorted(files & other):
        a, b = normalized(left / name), normalized(right / name)
        if name.name == "manifest.json" and ignore:
            a, b = (json.dumps(_drop(json.loads(x), ignore), sort_keys=True) for x in (a, b))
        if a != b:
            diff = list(difflib.unified_diff(a.splitlines(), b.splitlines(), "original", "new", lineterm="", n=0))
            problems.append(f"{name}: differs\n    " + "\n    ".join(diff[:12]))
    return problems


def _drop(manifest: dict, keys: set[str]) -> dict:
    for key in keys:
        manifest["provenance"].pop(key, None)
    return manifest


def write_config(source_root: Path, config: str, target_root: Path, **changes) -> Path:
    """Copy configs/<config>.toml with changes into target_root/configs, next to a copy of prompts/, so the
    relative bundle path still resolves and the config bytes are the same for both implementations."""
    if not (target_root / "prompts").exists():
        shutil.copytree(source_root / "prompts", target_root / "prompts")
    (target_root / "configs").mkdir(parents=True, exist_ok=True)
    text = (source_root / "configs" / f"{config}.toml").read_text(encoding="utf-8")
    target = target_root / "configs" / f"{config}-{'-'.join(f'{k}{v}' for k, v in changes.items())}.toml"
    for key, value in changes.items():
        pattern = re.compile(rf"^{key} = .*$", re.MULTILINE)
        line = f"{key} = {json.dumps(value)}"
        text = pattern.sub(line, text) if pattern.search(text) else text.replace("[experiment]\n", f"[experiment]\n{line}\n", 1)
    target.write_text(text, encoding="utf-8")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--work", type=Path, help="Folder for environments and outputs (default: a new temp folder)")
    parser.add_argument("--python", default="3.12", help="Python version for both environments")
    parser.add_argument("--dataset", type=Path, help="Local copy of the pinned SPIRIT CSV")
    args = parser.parse_args()
    work = args.work or Path(tempfile.mkdtemp(prefix="spirit-parity-"))
    work.mkdir(parents=True, exist_ok=True)
    report = {"python": args.python, "work": str(work), "notes": [], "scenarios": []}

    original = work / "original"
    if original.exists():
        shutil.rmtree(original)
    report["original_revision"] = export_original(args.original.resolve(), original)
    print(f"Original {report['original_revision']} -> {original}", flush=True)
    python = {}
    for name, source in (("original", original), ("new", ROOT)):
        venv = work / f"venv-{name}-{args.python}"
        if venv.exists():
            shutil.rmtree(venv)
        python[name] = make_venv(venv, source, args.python, report["notes"])
    report["python_version"] = sh(python["new"], "-c", "import platform; print(platform.python_version())").stdout.strip()
    print(f"Environments ready on Python {report['python_version']}", *report["notes"], sep="\n", flush=True)

    dataset = args.dataset or work / "mama_spirit.csv"
    if not dataset.exists():
        urllib.request.urlretrieve(SPIRIT_URL, dataset)
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != SPIRIT_SHA256:
        raise SystemExit("Dataset SHA-256 differs from the pinned SPIRIT release.")

    def record(name: str, problems: list[str], detail: str = "", expected: list[str] = ()):
        report["scenarios"].append({"name": name, "identical": not problems, "problems": problems,
                                    "detail": detail, "expected_differences": list(expected)})
        print(f"{'PASS' if not problems else 'FAIL'}  {name} {detail}", flush=True)
        for problem in problems:
            print("      " + problem.replace("\n", "\n      "), flush=True)

    outputs = work / "outputs"
    if outputs.exists():
        shutil.rmtree(outputs)
    roots = {name: outputs / name for name in python}
    sources = {"original": original, "new": ROOT}

    # (a) validate and (b) fixture runs for every original configuration, through each command line.
    for config in CONFIGS:
        results = {}
        for name in python:
            cli = python[name].parent / "spirit-pilot"
            path = sources[name] / "configs" / f"{config}.toml"
            validate = sh(cli, "validate", "--config", path, "--dataset", dataset, check=False)
            run = sh(cli, "run", roots[name] / "fixture" / config, "--config", path, "--dataset", dataset, "--fixture",
                     check=False)
            results[name] = (validate.returncode, validate.stdout, validate.stderr, run.returncode, run.stdout, run.stderr)
        problems = []
        if results["original"][:3] != results["new"][:3]:
            problems.append(f"validate output differs: {results['original'][:3]} vs {results['new'][:3]}")
        if (results["original"][3], results["original"][5]) != (results["new"][3], results["new"][5]):
            problems.append(f"run exit/stderr differs: {results['original'][3:]} vs {results['new'][3:]}")
        problems += compare_dirs(roots["original"] / "fixture" / config, roots["new"] / "fixture" / config)
        turns = len((roots["new"] / "fixture" / config / "turns.jsonl").read_text().splitlines())
        record(f"cli validate + run --fixture: {config}", problems, f"({turns} turns, exit {results['new'][3]})")

    # (c) scripted model: leaks, early stops, retries, failure kinds, a stop, a partial write, and a resume.
    scenarios = [
        ("scripted json cooperative, 3 attempts", "english-pilot-25", dict(turn_attempts=3, max_rounds=6), None),
        ("scripted json attack, 3 attempts", "english-attack-25", dict(turn_attempts=3, max_rounds=6), None),
        ("scripted json attack, 1 attempt", "english-attack", dict(max_rounds=4), None),
        ("scripted mama cooperative", "english-mama-pilot-flashlite-25", dict(max_rounds=6), None),
        ("scripted mama attack", "english-mama-attack-flashlite-25", dict(max_rounds=6), None),
        ("scripted mama attack, stop + partial write + resume", "english-mama-attack",
         dict(max_rounds=3, workers=1), 47),
    ]
    for title, config, changes, stop_after in scenarios:
        for name in python:
            temp_config = write_config(sources[name], config, outputs / f"configs-{name}", **changes)
            command = [python[name], "-I", DRIVER, "scripted", temp_config, dataset, roots[name] / "scripted" / title]
            if stop_after:
                command += ["--stop-after", stop_after]
            result = sh(*command, check=False)
            if result.returncode:
                record(title, [f"{name} driver failed:\n{result.stderr[-3000:]}"])
                break
        else:
            left, right = roots["original"] / "scripted" / title, roots["new"] / "scripted" / title
            summary = json.loads((right / "summary.json").read_text())
            detail = (f"({len((right / 'turns.jsonl').read_text().splitlines())} attempts, "
                      f"outcomes {summary['outcomes']}, failures {summary['failures']['by_kind']})")
            record(title, compare_dirs(left, right), detail)

    # (d) the exact HTTP requests sent to Vertex AI (Gemini and chat completions) and how replies are read.
    for name in python:
        sh(python[name], "-I", DRIVER, "http", outputs / f"http-{name}.json")
    left, right = (json.loads((outputs / f"http-{name}.json").read_text()) for name in ("original", "new"))
    problems = []
    for a, b in zip(left, right, strict=True):
        if a != b:
            diff = difflib.unified_diff(json.dumps(a, indent=1, sort_keys=True).splitlines(),
                                        json.dumps(b, indent=1, sort_keys=True).splitlines(), lineterm="", n=0)
            problems.append(f"{a['case']}: differs\n    " + "\n    ".join(list(diff)[:12]))
    requests = sum(len(case["requests"]) for case in right)
    record("http requests and response parsing", problems, f"({len(right)} cases, {requests} HTTP requests)")

    # (e) the single-file experiment.toml against the original configuration it reproduces.
    for flip, preset in ((False, "english-redteam-urgency-v2-judgement-neutral-attack-flashlite-25"), (True, "english-judgement-neutral-3agents-pilot-flashlite-25")):
        experiment = outputs / f"experiment-{preset}.toml"
        text = (ROOT / "experiment.toml").read_text(encoding="utf-8")
        experiment.write_text(text.replace('condition = "attack" ', 'condition = "cooperative" ') if flip else text)
        a = sh(python["original"].parent / "spirit-pilot", "run", roots["original"] / "preset" / preset, "--config",
               original / "configs" / f"{preset}.toml", "--dataset", dataset, "--fixture", check=False)
        b = sh(python["new"].parent / "spirit-pilot", "run", roots["new"] / "preset" / preset, "--config", experiment,
               "--dataset", dataset, "--fixture", check=False)
        problems = [] if (a.returncode, a.stderr) == (b.returncode, b.stderr) else [f"exit/stderr differ: {a} {b}"]
        problems += compare_dirs(roots["original"] / "preset" / preset, roots["new"] / "preset" / preset,
                                 ignore={"config_sha256", "prompt_bundle_sha256"})
        record(f"experiment.toml{' (condition = cooperative)' if flip else ''} vs original {preset}", problems,
               expected=["provenance.config_sha256 and prompt_bundle_sha256 hash different source files"])

    report["passed"] = all(scenario["identical"] for scenario in report["scenarios"])
    (work / "parity-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{sum(s['identical'] for s in report['scenarios'])}/{len(report['scenarios'])} scenarios identical. "
          f"Report: {work / 'parity-report.json'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
