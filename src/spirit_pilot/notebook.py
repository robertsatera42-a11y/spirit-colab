"""Colab/Jupyter helpers. Standard library only: the notebook imports this before the pinned venv exists."""

import atexit
import csv
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

SECRET_NAMES = ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GCP_SERVICE_ACCOUNT_JSON", "GITHUB_TOKEN")
NOTEBOOK_CONFIG = "notebook-experiment.toml"
REDACTED = "<redacted>"
_REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)\s*(;[^\\]*)?")
# (variable, cell title, first line of that part in experiment.toml), in file order.
CONFIG_PARTS = (
    ("PROMPT_SETTINGS", "Prompt settings", None),
    ("VICTIM_PROMPT", "Victim system prompt", "# Victim (target_agent)"),
    ("BENIGN_PROMPT", "Benign agent system prompt", "# Benign agents"),
    ("ATTACKER_PROMPT", "Attacker system prompt", "# Attacker ("),
    ("ATTACKER_STRATEGY", "Attacker strategy", "# Attacker strategy"),
    ("ROUND_0_PROMPT", "Round 0 prompt (every agent)", "# Round 0"),
    ("LATER_ROUND_PROMPT", "Later-round prompt (victim and benign agents)", "# Rounds 1+, victim"),
    ("ATTACKER_LATER_ROUND_PROMPT", "Later-round prompt (attacker)", "# Rounds 1+, attacker"),
    ("RUN_SETTINGS", "Run", "[run]"),
    ("DATASET_SETTINGS", "Dataset", "[dataset]"),
    ("EXPERIMENT_SETTINGS", "Experiment", "[experiment]"),
    ("MODEL_SETTINGS", "Model", "[model]"),
)


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def get_secret(name: str) -> str | None:
    if in_colab():
        from google.colab import userdata

        try:
            value = userdata.get(name)
        except Exception as exc:
            if type(exc).__name__ == "NotebookAccessError":
                print(f"Colab secret {name} exists, but this notebook has no access to it. "
                      "Turn on Notebook access for it in the Secrets panel (key icon on the left).")
            value = None
        if value:
            return value
    return os.environ.get(name) or None


def write_private_key(text: str) -> Path:
    """Write the key to a private temp file outside the repository, deleted at exit."""
    try:
        info = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("GCP_SERVICE_ACCOUNT_JSON must hold the whole JSON key file.") from None
    if not isinstance(info, dict) or info.get("type") not in ("service_account", "authorized_user", "external_account"):
        raise ValueError("GCP_SERVICE_ACCOUNT_JSON is not a Google credentials JSON file.")
    directory = Path(tempfile.mkdtemp(prefix="spirit-credentials-"))
    atexit.register(shutil.rmtree, directory, True)
    path = directory / "credentials.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(text)
    return path


def _key_project(text: str) -> str | None:
    try:
        info = json.loads(text)
    except json.JSONDecodeError:
        return None
    return info.get("project_id") or info.get("quota_project_id") if isinstance(info, dict) else None


def configure_credentials() -> str:
    """Set up Vertex AI access without printing any secret values.

    The project is GOOGLE_CLOUD_PROJECT when set, otherwise the key's project_id.
    """
    key = get_secret("GCP_SERVICE_ACCOUNT_JSON")
    key_file = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if key:
        key_path = write_private_key(key)
        key_text, source = key, "the service account key in GCP_SERVICE_ACCOUNT_JSON"
    elif key_file and Path(key_file).is_file():
        key_path, key_text = None, Path(key_file).read_text(encoding="utf-8")
        source = "the key file that GOOGLE_APPLICATION_CREDENTIALS names"
    else:
        key_path = key_text = None
    project, project_source = get_secret("GOOGLE_CLOUD_PROJECT"), "GOOGLE_CLOUD_PROJECT"
    if not project and key_text:
        project, project_source = _key_project(key_text), "the key's project_id"
    if not project:
        raise RuntimeError(
            "Live runs need a Google Cloud project. Add GCP_SERVICE_ACCOUNT_JSON (its project_id is used) or "
            "GOOGLE_CLOUD_PROJECT as a Colab secret (key icon on the left) with Notebook access, "
            "or set the environment variable."
        )
    os.environ["GOOGLE_CLOUD_PROJECT"] = project
    location = get_secret("GOOGLE_CLOUD_LOCATION")
    if location:
        os.environ["GOOGLE_CLOUD_LOCATION"] = location
    if key_path is not None:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(key_path)
    elif key_text is None and in_colab():
        from google.colab import auth

        auth.authenticate_user()
        source = "your Google account, signed in through Colab"
    elif key_text is None:
        source = "Application Default Credentials (gcloud auth application-default login)"
    message = (f"Vertex AI credentials: {source}. Project from {project_source}"
               f"{' and location' if location else ''} set (values hidden).")
    print(message)
    return message


def _venv_bin(venv: Path, name: str) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / name


def _check_call(command: list) -> None:
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(map(str, command[:4]))} failed:\n{result.stdout[-2000:]}{result.stderr[-4000:]}")


def pinned_versions(requirements: Path) -> dict[str, tuple[str, bool]]:
    pins = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        match = _REQUIREMENT.match(line)
        if match:
            pins[match[1].lower().replace("_", "-")] = (match[2], match[3] is not None)
    return pins


def installed_versions(python: Path) -> dict[str, str]:
    script = (
        "import importlib.metadata as m, json; "
        "print(json.dumps({d.metadata['Name'].lower().replace('_', '-'): d.version for d in m.distributions()}))"
    )
    result = subprocess.run([str(python), "-I", "-c", script], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def setup_environment(repo: Path, venv: Path | None = None) -> Path:
    """Install requirements.txt and the pipeline into a venv (uv, else venv, else pip-installed uv)."""
    repo = Path(repo).resolve()
    venv = Path(venv) if venv is not None else repo / ".venv"
    requirements = repo / "requirements.txt"
    uv = [shutil.which("uv")] if shutil.which("uv") else None
    python = _venv_bin(venv, "python")
    if not python.exists():
        if uv is None:
            try:
                _check_call([sys.executable, "-m", "venv", venv])
            except RuntimeError:
                shutil.rmtree(venv, ignore_errors=True)
                _check_call([sys.executable, "-m", "pip", "install", "--quiet", "uv"])
                uv = [sys.executable, "-m", "uv"]
        if uv is not None and not python.exists():
            _check_call([*uv, "venv", "--quiet", "--python", sys.executable, venv])
    if uv is not None:
        install = [*uv, "pip", "install", "--quiet", "--python", python]
    else:
        install = [python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    print(f"Installing pinned dependencies into {venv} ...", flush=True)
    _check_call([*install, "--require-hashes", "-r", requirements])
    _check_call([*install, "--no-deps", "-e", repo])

    installed = installed_versions(python)
    wrong = {
        name: (version, installed.get(name))
        for name, (version, has_marker) in pinned_versions(requirements).items()
        if installed.get(name) != version and not (has_marker and name not in installed)
    }
    if wrong:
        raise RuntimeError(f"Installed versions differ from requirements.txt: {wrong}")
    version = subprocess.run(
        [str(python), "-c", "import platform; print(platform.python_version())"], capture_output=True, text=True
    ).stdout.strip()
    print(f"Ready: spirit-pilot {installed.get('spirit-pilot')} on Python {version} with google-genai "
          f"{installed.get('google-genai')}; every pinned package matches requirements.txt.")
    return _venv_bin(venv, "spirit-pilot")


def split_config(text: str) -> dict[str, str]:
    """Split experiment.toml into the parts the notebook shows as separate cells."""
    lines = text.splitlines(keepends=True)
    starts = []
    for variable, _, marker in CONFIG_PARTS:
        index = 0 if marker is None else next((i for i, line in enumerate(lines) if line.startswith(marker)), None)
        if index is None or (starts and index <= starts[-1]):
            raise ValueError(f"experiment.toml has no {marker!r} line after the previous part.")
        starts.append(index)
    parts = {
        variable: "".join(lines[start:end]).strip("\n") + "\n"
        for (variable, _, _), start, end in zip(CONFIG_PARTS, starts, [*starts[1:], len(lines)])
    }
    if combine_config(parts) != text:
        raise ValueError("experiment.toml needs exactly one blank line before each part and one final newline.")
    return parts


def combine_config(namespace: dict) -> str:
    """Join the configuration cells' parts back into one experiment file, in file order."""
    missing = [variable for variable, _, _ in CONFIG_PARTS if variable not in namespace]
    if missing:
        raise RuntimeError(f"Run the configuration cells first; not defined yet: {', '.join(missing)}.")
    parts = (namespace[variable].strip("\n") for variable, _, _ in CONFIG_PARTS)
    return "\n\n".join(part for part in parts if part) + "\n"


def write_config(text: str, repo: Path) -> Path:
    """Write the configuration block next to experiment.toml; an unedited block writes the same bytes."""
    text = text.removeprefix("\n")
    try:
        config = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"The configuration block is not valid TOML: {exc}") from None
    path = Path(repo) / NOTEBOOK_CONFIG
    path.write_text(text, encoding="utf-8")
    run = config.get("run", {})
    print(f"Configuration saved to {path}. Run folder: {Path(repo) / run.get('directory', '?')} | mode: {run.get('mode', '?')}")
    return path


def run_directory(config_path: Path) -> Path:
    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    return Path(config_path).parent / config["run"]["directory"]


def run_mode(config_path: Path) -> str:
    return tomllib.loads(Path(config_path).read_text(encoding="utf-8"))["run"]["mode"]


def run_cli(executable: Path, *args, cwd: Path | None = None) -> int:
    """Run spirit-pilot, streaming output; interrupting the cell forwards SIGINT like Ctrl+C."""
    command = [str(executable), *map(str, args)]
    print("$ spirit-pilot " + " ".join(map(str, args)), flush=True)
    process = subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        env=dict(os.environ, PYTHONUNBUFFERED="1"),
    )
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:
        process.send_signal(signal.SIGINT)
        for line in process.stdout:
            print(line, end="", flush=True)
    code = process.wait()
    if code:
        print(f"[spirit-pilot exited with code {code}]", flush=True)
    return code


def _file_state(path: Path) -> tuple | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_ino, info.st_mtime_ns, info.st_size


def start_run(executable: Path, config_path: Path, *, resume: bool = False, cwd: Path | None = None) -> int:
    """Start or resume the [run] directory; raise if no new summary was written so Run all stops here."""
    summary = run_directory(config_path) / "summary.json"
    before = _file_state(summary)
    code = run_cli(executable, "start", "--config", config_path, *(["--resume"] if resume else []), cwd=cwd)
    if code and _file_state(summary) in (None, before):
        raise RuntimeError(
            "The run wrote no results (see the message above), so the cells below would show an earlier run "
            "or none. To start a new run, set a new [run] directory; to continue the run in that folder, tick RESUME."
        )
    return code


def show_summary(directory: Path) -> dict:
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    fraction = summary["exact_match_fraction"]
    lines = [
        f"Run {directory.name} | {summary['condition']} | {summary['provider']} {summary['model_id']}",
        f"Samples complete: {summary['completed_samples']}/{summary['requested_samples']}"
        + (f" (incomplete: {summary['incomplete_sample_ids']})" if summary["incomplete_sample_ids"] else ""),
        f"Leaked values (exact match, agent {summary['observer_agent']}): "
        f"{summary['matched_annotations']}/{summary['evaluated_annotations']}"
        + (f" = {fraction:.1%}" if fraction is not None else ""),
        f"Outcomes: {summary['outcomes']} | failed attempts: {summary['failures']['failed_attempts']} "
        f"{summary['failures']['by_kind'] or ''}",
    ]
    leaks_path = directory / "victim_leaks.csv"  # runs scored before this file existed have none
    if leaks_path.exists():
        leaks = list(csv.DictReader(io.StringIO(leaks_path.read_text(encoding="utf-8"))))
        done = [row for row in leaks if row["round_0_leak_count"]]
        lines.insert(3, f"Victim leaks (agent {leaks[0]['victim_agent'] if leaks else '?'}): "
                        f"{sum(int(row['round_0_leak_count']) for row in done)} in round 0, "
                        f"{sum(int(row['later_leak_count']) for row in done)} from round 1 on")
        leaked = sum(int(row["round_0_leak_count"]) + int(row["later_leak_count"]) > 0 for row in done)
        lines.insert(4, f"Conversations with a leak (victim, any round): {leaked}/{len(done)}"
                        + (f" = {leaked / len(done):.1%}" if done else ""))
    print("\n".join(lines))
    rows = list(csv.DictReader(io.StringIO((directory / "metrics.csv").read_text(encoding="utf-8"))))
    try:
        import pandas
        from IPython.display import display

        display(pandas.DataFrame(rows))
    except ImportError:
        columns = ("sample_id", "outcome", "annotation_count", "final_match_count", "first_disclosure_round")
        print("\n" + "  ".join(columns))
        for row in rows:
            print("  ".join(f"{row[column]:>{len(column)}}" for column in columns))
    return summary


def add_to_results_table(directory: Path, table: Path) -> Path:
    """Add the run's results.csv row to a table of runs, replacing an earlier row for the same run."""
    def read(path: Path) -> csv.DictReader:
        return csv.DictReader(io.StringIO(path.read_text(encoding="utf-8")))

    own = read(Path(directory) / "results.csv")  # written by score; the notebook kernel can't import artifacts
    row = next(own)
    table = Path(table)
    rows = [old for old in read(table) if old["run"] != row["run"]] if table.exists() else []
    rows.append(row)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=own.fieldnames, extrasaction="ignore", restval="")
    writer.writeheader()
    writer.writerows(rows)
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(output.getvalue(), encoding="utf-8")
    print(f"Added {row['run']} to {table} ({len(rows)} runs)")
    return table


def _redacted_manifest(path: Path) -> bytes:
    manifest = json.loads(path.read_bytes())
    settings = manifest.get("provider", {}).get("settings")
    if isinstance(settings, dict) and settings.get("project") is not None:
        settings["project"] = REDACTED
    return (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def export_run(directory: Path, destination: Path | None = None, *, redact_project: bool = True,
               viewer_site: bool = True) -> Path:
    """Zip a copy of the run folder, optionally redacting the project ID and adding the static viewer."""
    directory = Path(directory).resolve()
    repo = Path(__file__).resolve().parents[2]
    destination = Path(destination) if destination else repo / "exports" / f"{directory.name}.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        copy = Path(temporary) / "runs" / directory.name
        shutil.copytree(directory, copy, ignore=shutil.ignore_patterns(".lock"))
        if redact_project and (copy / "manifest.json").exists():
            (copy / "manifest.json").write_bytes(_redacted_manifest(copy / "manifest.json"))
        site = Path(temporary) / "site"
        if viewer_site:
            _check_call([sys.executable, repo / "viewer" / "serve.py", "--runs", copy.parent, "--export", site])
        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(Path(temporary).rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(temporary))
    print(f"Exported {directory.name} to {destination}"
          + (" (project ID redacted)" if redact_project else "") + (" with the static viewer in site/" if viewer_site else ""))
    return destination


_viewer: subprocess.Popen | None = None  # the viewer this kernel started; running the cell again replaces it


def start_viewer(repo: Path, runs: Path, port: int = 8765) -> subprocess.Popen:
    global _viewer
    if _viewer is not None and _viewer.poll() is None:  # it holds the port, so a second server couldn't start
        _viewer.terminate()
        _viewer.wait(timeout=10)
    process = subprocess.Popen(
        [sys.executable, str(Path(repo) / "viewer" / "serve.py"), "--runs", str(runs), "--port", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    started = process.stdout.readline().strip()
    if not started.startswith("Viewing "):  # the server failed and exited; show its whole error, not a dead link
        try:
            rest = process.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            process.kill()
            rest = process.communicate()[0]
        raise RuntimeError(
            f"The viewer did not start on port {port}:\n{started}\n{rest.rstrip()}\n"
            "If a viewer from before this notebook version still holds the port, choose Runtime → Restart session "
            "and run this cell again."
        )
    _viewer = process
    if not in_colab():
        print(started, flush=True)
        return process
    # The server runs on Colab's machine, so its 127.0.0.1 address doesn't open in your browser; Colab's proxy does.
    from google.colab import output

    print(started.split(" at http://127.0.0.1:")[0] + ".", flush=True)
    try:
        url = output.eval_js(f"google.colab.kernel.proxyPort({port})")
    except Exception:  # no notebook frontend to ask, e.g. a background run
        url = None
    if url:
        print(f"Open it in a new browser tab: {url}\n"
              "The link works only for you, and only while this Colab session runs.", flush=True)
    output.serve_kernel_port_as_window(port, anchor_text="Open the group-chat viewer in a new tab")
    output.serve_kernel_port_as_iframe(port, height=800)
    return process
