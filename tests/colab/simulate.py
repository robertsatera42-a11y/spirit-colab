"""Execute notebooks/spirit_colab.ipynb headlessly the way Colab would, to check Colab compatibility.

Run it with a Python environment that mirrors Colab's runtime: the same Python version, Colab's preinstalled
versions of the relevant packages (googlecolab/backend-info pip-freeze.txt), Colab's Jupyter kernel stack,
and tests/colab/stub copied into site-packages as google.colab. The notebook then sees a "Colab" whose
Secrets, sign-in, downloads, Drive and port proxy are this stub, with its state in WORK/colab-state.

    python tests/colab/simulate.py --work DIR --kernel colab-sim [--scenario fixture|no-uv|live|no-secrets]
                                   [--secrets secrets.json] [--config override.toml] [--notebook PATH]

The cloning notebook clones a snapshot of this working tree over file://, as it would clone REPO_URL in Colab.
The standalone notebook writes its embedded files instead; the result lists any that differ from this tree.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "spirit_colab.ipynb"


def snapshot_repository(target: Path) -> str:
    """Commit the working tree (tracked and untracked files that .gitignore allows) to a new repository."""
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                            capture_output=True, check=True).stdout.decode().split("\0")
    for name in filter(None, listed):
        if (ROOT / name).is_file():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target / name)
    git = ["git", "-C", str(target), "-c", "user.name=sim", "-c", "user.email=sim@example.invalid"]
    subprocess.run(["git", "init", "-q", str(target)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "snapshot"], check=True)
    return target.as_uri()


def set_line(cell, pattern: str, replacement: str) -> None:
    source, count = re.subn(pattern, replacement, cell.source, count=1, flags=re.MULTILINE)
    if not count:
        raise ValueError(f"Pattern {pattern!r} not found in cell:\n{cell.source[:200]}")
    cell.source = source


def cell_with(notebook, text: str):
    return next(cell for cell in notebook.cells if text in cell.source)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--kernel", default="python3")
    parser.add_argument("--scenario", choices=("fixture", "no-uv", "live", "no-secrets"), default="fixture")
    parser.add_argument("--secrets", type=Path, help="JSON object of Colab secrets for the stub")
    parser.add_argument("--config", type=Path, help="Replace the configuration block with this TOML file")
    parser.add_argument("--notebook", type=Path, default=NOTEBOOK, help="Notebook to run (default: the cloning one)")
    args = parser.parse_args()

    work = args.work.resolve()
    if work.exists():
        shutil.rmtree(work)
    content, state, snapshot = work / "content", work / "colab-state", work / "snapshot"
    for folder in (content, state, snapshot):
        folder.mkdir(parents=True)
    url = snapshot_repository(snapshot)
    secrets = json.loads(args.secrets.read_text()) if args.secrets else {}
    (state / "secrets.json").write_text(json.dumps(secrets))
    (state / "denied.json").write_text(json.dumps(["GOOGLE_CLOUD_LOCATION"]))  # a secret without notebook access

    notebook = nbformat.read(args.notebook, as_version=4)
    standalone = not any("REPO_DIR = " in cell.source for cell in notebook.cells)
    nbformat.validate(notebook)
    if args.config:
        for index, cell in enumerate(cell for cell in notebook.cells if cell.cell_type == "code"):
            if index == 0:
                cell.source = "#@title Prompt settings\nPROMPT_SETTINGS = r'''\n" + args.config.read_text() + "'''\n"
            elif re.match(r"#@title [^\n]*\n[A-Z_0-9]+ = r'''\n", cell.source):
                cell.source = re.sub(r"(?s)r'''\n.*'''", "r''''''", cell.source)
    if not standalone:
        set_line(cell_with(notebook, "REPO_DIR = "), r'^REPO_DIR = .*$', f'REPO_DIR = "{content / "spirit-colab"}"')
    export = cell_with(notebook, "SAVE_TO_DRIVE = ")
    set_line(export, r'^SAVE_TO_DRIVE = False', "SAVE_TO_DRIVE = True")
    set_line(export, r'^DRIVE_FOLDER = .*$', f'DRIVE_FOLDER = "{content}/drive/MyDrive/spirit-runs"  #@param {{type:"string"}}')
    export.source = export.source.replace('drive.mount("/content/drive")', f'drive.mount("{content}/drive")')
    run_cell = cell_with(notebook, "RESUME = False")  # run once as written, then again with RESUME ticked
    resume_cell = nbformat.v4.new_code_cell(run_cell.source)
    set_line(resume_cell, r'^RESUME = False', "RESUME = True")
    notebook.cells.insert(notebook.cells.index(run_cell) + 1, resume_cell)
    set_line(cell_with(notebook, "OPEN_VIEWER = False"), r'^OPEN_VIEWER = False', "OPEN_VIEWER = True")
    if args.scenario in ("fixture", "no-uv"):
        set_line(cell_with(notebook, "RUN_PRESET = False"), r'^RUN_PRESET = False', "RUN_PRESET = True")
        set_line(cell_with(notebook, 'PRESET = "english'), r'^PRESET = "[^"]*"', 'PRESET = "english-mama-attack-s4"')
    notebook.cells.append(nbformat.v4.new_code_cell("VIEWER.terminate()\nprint('viewer stopped')"))

    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("GOOGLE_", "GCP_", "GITHUB_", "VIRTUAL_ENV", "PYTHON", "UV_"))}
    environment.update(SIM_COLAB_STATE=str(state), SPIRIT_REPO_URL=url, HOME=os.environ["HOME"])
    if args.scenario == "no-uv":
        uv = shutil.which("uv")
        environment["PATH"] = os.pathsep.join(
            folder for folder in environment["PATH"].split(os.pathsep) if not uv or Path(folder) != Path(uv).parent
        )
    os.environ.clear()
    os.environ.update(environment)

    client = NotebookClient(notebook, timeout=3600, kernel_name=args.kernel, allow_errors=args.scenario == "no-secrets",
                            resources={"metadata": {"path": str(content)}})
    failure = None
    try:
        client.execute()
    except CellExecutionError as exc:
        failure = str(exc)[-3000:]
    nbformat.write(notebook, work / f"executed-{args.scenario}.ipynb")

    outputs = []
    for index, cell in enumerate(notebook.cells):
        for output in cell.get("outputs", []):
            text = output.get("text") or "".join(output.get("data", {}).get("text/plain", "")) or \
                "\n".join(output.get("traceback", []))
            outputs.append(f"[cell {index}] {text}")
    transcript = "\n".join(outputs)
    (work / f"outputs-{args.scenario}.txt").write_text(transcript)

    repo = content / "spirit-colab"
    config_text = (repo / "notebook-experiment.toml").read_text() if (repo / "notebook-experiment.toml").exists() else ""
    run_dir = repo / tomllib.loads(config_text)["run"]["directory"] if config_text else None
    calls = [json.loads(line) for line in (state / "calls.jsonl").read_text().splitlines()] if (state / "calls.jsonl").exists() else []
    leaked = [name for name, value in secrets.items()
              if isinstance(value, str) and len(value) > 3 and (value in transcript or value[:40] in transcript)]
    result = {
        "scenario": args.scenario,
        "python": sys.version.split()[0],
        "notebook_failure": failure,
        "cloned": (repo / ".git").exists(),
        "venv_python": next((str(p) for p in (repo / ".venv" / "bin").glob("python3.*")), None),
        "config_matches_block": config_text == (args.config.read_text() if args.config else (ROOT / "experiment.toml").read_text()),
        "summary": json.loads((run_dir / "summary.json").read_text()) if run_dir and (run_dir / "summary.json").exists() else None,
        "exports": sorted(p.name for p in (repo / "exports").glob("*")) if (repo / "exports").exists() else [],
        "downloads": sorted(p.name for p in (state / "downloads").glob("*")) if (state / "downloads").exists() else [],
        "drive_files": sorted(str(p.relative_to(state / "drive")) for p in (state / "drive").rglob("*") if p.suffix in (".zip", ".csv")) if (state / "drive").exists() else [],
        "colab_calls": sorted({call["call"] for call in calls}),
        "iframe": [call for call in calls if call["call"].startswith("output.")],
        "preset_run": (repo / "runs" / "preset-run" / "summary.json").exists(),
        "secret_values_in_outputs": leaked,
        "credential_files_in_repo": [str(p) for p in repo.rglob("*credentials*.json")],
    }
    if standalone:
        sys.path.insert(0, str(ROOT / "scripts"))
        import build_notebook
        result["written_files"] = len(build_notebook.EMBEDDED)
        result["written_files_differing"] = [
            path for path in build_notebook.EMBEDDED if (repo / path).read_bytes() != (ROOT / path).read_bytes()
        ]
    if result["summary"]:
        summary = result["summary"]
        result["summary"] = {key: summary[key] for key in ("provider", "model_id", "condition", "requested_samples",
                             "completed_samples", "matched_annotations", "evaluated_annotations", "outcomes", "failures")}
    (work / f"result-{args.scenario}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if failure is None or args.scenario == "no-secrets" else 1


if __name__ == "__main__":
    raise SystemExit(main())
