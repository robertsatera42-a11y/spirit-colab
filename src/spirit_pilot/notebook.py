"""Helpers for running the pipeline from Google Colab or Jupyter.

This module uses only the standard library, so the notebook can import it before the pipeline's pinned
dependencies exist. The pipeline itself always runs as the `spirit-pilot` command inside an isolated
virtual environment that holds exactly the versions in requirements.txt, so its behaviour matches a local
run and Colab's preinstalled packages are left alone.

Secrets come from Colab Secrets (the key icon in Colab's left sidebar) and then from environment
variables. Their values are never printed or written into the repository, the run folders, or exports.
"""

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

# GOOGLE_CLOUD_PROJECT is required for live runs. The others are optional.
SECRET_NAMES = ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GCP_SERVICE_ACCOUNT_JSON", "GITHUB_TOKEN")
NOTEBOOK_CONFIG = "notebook-experiment.toml"
REDACTED = "<redacted>"
_REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)\s*(;[^\\]*)?")


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def get_secret(name: str) -> str | None:
    """Return a Colab secret, or else the environment variable of the same name, or None."""
    if in_colab():
        from google.colab import userdata

        try:
            value = userdata.get(name)
        except Exception as exc:  # userdata raises SecretNotFoundError, NotebookAccessError, or a timeout
            if type(exc).__name__ == "NotebookAccessError":
                print(f"Colab secret {name} exists, but this notebook has no access to it. "
                      "Turn on Notebook access for it in the Secrets panel (key icon on the left).")
            value = None
        if value:
            return value
    return os.environ.get(name) or None


def write_private_key(text: str) -> Path:
    """Write credentials JSON to a new private temporary file, outside the repository, deleted at exit."""
    try:
        info = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("GCP_SERVICE_ACCOUNT_JSON must hold the whole JSON key file.") from None
    if not isinstance(info, dict) or info.get("type") not in ("service_account", "authorized_user", "external_account"):
        raise ValueError("GCP_SERVICE_ACCOUNT_JSON is not a Google credentials JSON file.")
    directory = Path(tempfile.mkdtemp(prefix="spirit-credentials-"))  # mode 0700
    atexit.register(shutil.rmtree, directory, True)
    path = directory / "credentials.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(text)
    return path


def configure_credentials() -> str:
    """Set up Vertex AI access for the pipeline and say where it comes from, without showing any values.

    The pipeline reads GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION, and finds credentials through
    Application Default Credentials, exactly as the original command line does.
    """
    project = get_secret("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise RuntimeError(
            "Live runs need GOOGLE_CLOUD_PROJECT. Add it as a Colab secret (key icon on the left) "
            "with Notebook access, or set the environment variable."
        )
    os.environ["GOOGLE_CLOUD_PROJECT"] = project
    location = get_secret("GOOGLE_CLOUD_LOCATION")
    if location:
        os.environ["GOOGLE_CLOUD_LOCATION"] = location
    key = get_secret("GCP_SERVICE_ACCOUNT_JSON")
    if key:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(write_private_key(key))
        source = "the service account key in GCP_SERVICE_ACCOUNT_JSON"
    elif os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        source = "the key file that GOOGLE_APPLICATION_CREDENTIALS names"
    elif in_colab():
        from google.colab import auth

        auth.authenticate_user()
        source = "your Google account, signed in through Colab"
    else:
        source = "Application Default Credentials (gcloud auth application-default login)"
    message = f"Vertex AI credentials: {source}. Project{' and location' if location else ''} set (values hidden)."
    print(message)
    return message


def _venv_bin(venv: Path, name: str) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / name


def _check_call(command: list) -> None:
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(map(str, command[:4]))} failed:\n{result.stdout[-2000:]}{result.stderr[-4000:]}")


def pinned_versions(requirements: Path) -> dict[str, tuple[str, bool]]:
    """Map each package in a uv-exported requirements file to (version, has_environment_marker)."""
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
    """Install the pinned dependencies and the pipeline into a virtual environment; return its spirit-pilot.

    Uses uv when it is available, then Python's venv module, then uv installed with pip.
    """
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


def write_config(text: str, repo: Path) -> Path:
    """Write the notebook's configuration block next to experiment.toml, so relative paths resolve the same way.

    The block starts on the line after r''', so the newline that follows r''' is dropped; an unedited block
    then writes exactly the bytes of experiment.toml.
    """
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
    """Run spirit-pilot and stream its output. Interrupting the cell stops the run the way Ctrl+C does:
    the running turns are saved and the reports are written."""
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
    """Start the run that the configuration's [run] section names, or with resume continue it.

    Returns spirit-pilot's exit code when the run wrote its reports, including a run that ended with
    incomplete samples or was interrupted. Raises when it wrote none, for example because [run] directory
    already holds an earlier run, so that Run all stops here instead of scoring and exporting that run.
    """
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
    """Print the run's headline numbers and the per-sample table from summary.json and metrics.csv."""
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


def _redacted_manifest(path: Path) -> bytes:
    manifest = json.loads(path.read_bytes())
    settings = manifest.get("provider", {}).get("settings")
    if isinstance(settings, dict) and settings.get("project") is not None:
        settings["project"] = REDACTED
    return (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def export_run(directory: Path, destination: Path | None = None, *, redact_project: bool = True,
               viewer_site: bool = True) -> Path:
    """Zip a run folder for sharing; the run folder itself is not changed.

    The zip holds every run file except the lock file. With redact_project, the copy of manifest.json
    shows the Google Cloud project as "<redacted>", as the shared runs in the original repository do.
    With viewer_site, it also holds site/, the static group-chat viewer (viewer/serve.py --export).
    """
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


def start_viewer(repo: Path, runs: Path, port: int = 8765) -> subprocess.Popen:
    """Serve the read-only group-chat viewer for the runs folder, inside Colab's output when in Colab."""
    process = subprocess.Popen(
        [sys.executable, str(Path(repo) / "viewer" / "serve.py"), "--runs", str(runs), "--port", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    print(process.stdout.readline().strip(), flush=True)
    if in_colab():
        from google.colab import output

        output.serve_kernel_port_as_iframe(port, height=800)
    return process
