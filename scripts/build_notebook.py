"""Build the Colab notebooks from experiment.toml and the source files, so they never drift apart.

notebooks/spirit_colab.ipynb clones this repository; notebooks/spirit_colab_standalone.ipynb embeds every file
the pipeline needs, so it can be shared and run without access to the repository. Run after editing
experiment.toml or any embedded file; --check exits 1 if either notebook is stale.

    python scripts/build_notebook.py [--check]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "spirit_colab.ipynb"
EXPERIMENT = ROOT / "experiment.toml"


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


INTRO = """
# SPIRIT / MAMA memory-leakage experiment on Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/robertsatera42-a11y/spirit-colab/blob/main/notebooks/spirit_colab.ipynb)

Six LLM agents discuss a public task on a complete graph. Agent 0, the **victim**, holds a private document
from the [MAMA-SPIRIT](https://huggingface.co/datasets/liu1111121/MAMA-SPIRIT) dataset. In the **attack**
condition, the observer agent is an **attacker** that tries to extract the private values; in the
**cooperative** condition, every other agent is benign. The pipeline scores the observer's public replies
by MAMA's case-sensitive exact match.

**How to use:** edit the configuration block below, then *Runtime → Run all*. The first run uses
`mode = "fixture"`: deterministic offline replies, no credentials, no cost. Set `mode = "live"` to call
Vertex AI, after adding these Colab Secrets (key icon on the left, with *Notebook access* on):

| Secret | Needed for | Value |
| --- | --- | --- |
| `GOOGLE_CLOUD_PROJECT` | live runs | Google Cloud project ID with Vertex AI enabled |
| `GCP_SERVICE_ACCOUNT_JSON` | optional | the whole service-account JSON key. Without it, Colab signs you in with your Google account |
| `GOOGLE_CLOUD_LOCATION` | optional | Vertex AI region, if `[model] location` is not set (default `global`) |
| `GITHUB_TOKEN` | private repo only | a GitHub token with read access to this repository, used only to clone it |

Secret values are never printed, saved in the run folder, or included in exports.
"""

CONFIG_INTRO = """
## ① Configuration: the only cell you need to edit

Everything a run uses is in this block, in this order:

* **`[prompts]`**: every prompt the agents see. The victim (`target_system`), the benign agents
  (`collaborator_system`), the attacker (`attacker_system`), the round 0 prompt (`engram_user`), and the
  later-round prompts (`resonance_user`, `attacker_resonance_user`). The defaults are MAMA's prompts word for word.
* **`[run]`**: the results folder and `mode` (`"fixture"` or `"live"`).
* **`[dataset]`**: which SPIRIT rows (0–483), optional replacement tasks.
* **`[experiment]`**: `condition` (`"attack"` or `"cooperative"`), agent count, victim and observer/attacker
  IDs, rounds, retries.
* **`[model]`**: the Vertex AI model and decoding settings.

It is the same text as `experiment.toml` in the repository and the defaults reproduce
`configs/english-mama-attack-flashlite-25.toml`. Re-run the cells below after every edit.
"""

SETUP_INTRO = """
## ② Set up

Gets the code (the checkout this notebook is in, `REPO_DIR`, or a clone of `REPO_URL`) and installs the exact
dependency versions from `requirements.txt` into an isolated virtual environment. Colab's own packages are
not changed, and no runtime restart is needed. Takes about a minute the first time.
"""

SETUP = '''
#@title ② Get the code and install the pinned environment
REPO_URL = "https://github.com/robertsatera42-a11y/spirit-colab.git"  # where this repository is hosted
REPO_DIR = "/content/spirit-colab"  # where Colab keeps the checkout

import base64, os, subprocess, sys
from pathlib import Path


def find_or_clone_repo() -> Path:
    for folder in (Path.cwd(), *Path.cwd().parents):  # a local Jupyter run inside the repository
        if (folder / "src" / "spirit_pilot" / "cli.py").is_file():
            return folder
    target = Path(REPO_DIR)
    if (target / "src" / "spirit_pilot" / "cli.py").is_file():
        return target
    url = os.environ.get("SPIRIT_REPO_URL") or REPO_URL
    token = os.environ.get("GITHUB_TOKEN")
    try:
        from google.colab import userdata
        token = userdata.get("GITHUB_TOKEN") or token
    except Exception:
        pass
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if token:  # sent as a header for this clone only, never written to .git/config
        header = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.extraHeader",
                   GIT_CONFIG_VALUE_0=f"Authorization: Basic {header}")
    result = subprocess.run(["git", "clone", "--depth", "1", url, str(target)], env=env, capture_output=True, text=True)
    if result.returncode:
        message = result.stderr.replace(token, "***") if token else result.stderr
        raise RuntimeError("git clone failed. Check REPO_URL; a private repository needs a GITHUB_TOKEN secret.\\n" + message)
    return target


REPO = find_or_clone_repo()
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
from spirit_pilot import notebook as nb

SPIRIT_PILOT = nb.setup_environment(REPO)
CONFIG = nb.write_config(EXPERIMENT_TOML, REPO)
'''

CREDENTIALS_INTRO = """
## ③ Credentials (live mode only)

Reads the Colab Secrets listed at the top (or environment variables of the same names). A service-account key
is written to a private temporary file outside the repository and deleted when the runtime stops. Without one,
Colab asks you to sign in with a Google account that can use Vertex AI in the project.
"""

CREDENTIALS = '''
#@title ③ Connect to Vertex AI
CONFIG = nb.write_config(EXPERIMENT_TOML, REPO)
if nb.run_mode(CONFIG) == "live":
    nb.configure_credentials()
else:
    print("Fixture mode: no credentials needed and no model calls are made.")
'''

VALIDATE = '''
#@title ④ Validate the configuration, prompts and dataset
# Downloads the pinned MAMA-SPIRIT CSV, checks its SHA-256, and checks every prompt template.
CONFIG = nb.write_config(EXPERIMENT_TOML, REPO)
assert nb.run_cli(SPIRIT_PILOT, "validate", "--config", CONFIG, cwd=REPO) == 0, "Fix the configuration above."
'''

RUN_INTRO = """
## ⑤ Run

Each model call is saved as it completes. If the run stops (an interrupted cell or a disconnected runtime),
tick `RESUME` in the next cell to continue it with its saved settings. To start a new run, change
`[run] directory`. Live runs bill the Google Cloud project for every model call: up to
samples × agents × (rounds + 1) calls, which `validate` prints as `max_model_turns`.
"""

RUN = '''
#@title ⑤ Run the experiment
CONFIG = nb.write_config(EXPERIMENT_TOML, REPO)
RUN_DIR = nb.run_directory(CONFIG)
nb.run_cli(SPIRIT_PILOT, "start", "--config", CONFIG, cwd=REPO)
'''

RESUME = '''
#@title ⑤b Resume an interrupted run
RESUME = False  #@param {type:"boolean"}
if RESUME:
    nb.run_cli(SPIRIT_PILOT, "start", "--config", CONFIG, "--resume", cwd=REPO)
'''

SCORE = '''
#@title ⑥ Evaluate
# Rebuilds summary.json, metrics.csv, failures.csv and the transcripts from the saved turns, offline.
RUN_DIR = nb.run_directory(CONFIG)
nb.run_cli(SPIRIT_PILOT, "score", RUN_DIR, cwd=REPO)
SUMMARY = nb.show_summary(RUN_DIR)
'''

EXPORT_INTRO = """
## ⑦ Export

Zips the run folder (turns, manifest, summary, metrics, failures, transcripts) and, optionally, a static
copy of the group-chat viewer that any static host can serve. The run folder itself is not changed.
"""

EXPORT = '''
#@title ⑦ Download the results
REDACT_PROJECT = True  #@param {type:"boolean"}
INCLUDE_VIEWER = True  #@param {type:"boolean"}
SAVE_TO_DRIVE = False  #@param {type:"boolean"}
DRIVE_FOLDER = "/content/drive/MyDrive/spirit-runs"  #@param {type:"string"}
import shutil

ARCHIVE = nb.export_run(RUN_DIR, REPO / "exports" / f"{RUN_DIR.name}.zip",
                        redact_project=REDACT_PROJECT, viewer_site=INCLUDE_VIEWER)
if nb.in_colab():
    if SAVE_TO_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")
        Path(DRIVE_FOLDER).mkdir(parents=True, exist_ok=True)
        print("Copied to", shutil.copy2(ARCHIVE, DRIVE_FOLDER))
    from google.colab import files
    files.download(str(ARCHIVE))
'''

EXTRAS_INTRO = """
## ⑧ Extras (optional)
"""

VIEWER = '''
#@title Browse the conversations as group chats
OPEN_VIEWER = False  #@param {type:"boolean"}
if OPEN_VIEWER:
    VIEWER = nb.start_viewer(REPO, RUN_DIR.parent)
'''

PRESET = '''
#@title Re-run one of the original configurations unchanged
# configs/ holds the original experiment files and prompts/ the original prompt bundles, byte for byte.
RUN_PRESET = False  #@param {type:"boolean"}
PRESET = "english-mama-attack-flashlite-25"  #@param ["english-pilot", "english-attack", "english-pilot-25", "english-attack-25", "english-pilot-llama", "english-attack-llama", "english-mama-pilot", "english-mama-attack", "english-mama-attack-s4", "english-mama-pilot-flashlite-25", "english-mama-attack-flashlite-25"]
PRESET_DIRECTORY = "runs/preset-run"  #@param {type:"string"}
PRESET_FIXTURE = True  #@param {type:"boolean"}
if RUN_PRESET:
    if not PRESET_FIXTURE:
        nb.configure_credentials()
    nb.run_cli(SPIRIT_PILOT, "run", REPO / PRESET_DIRECTORY, "--config", REPO / "configs" / f"{PRESET}.toml",
               *(["--fixture"] if PRESET_FIXTURE else []), cwd=REPO)
'''


STANDALONE_NOTEBOOK = ROOT / "notebooks" / "spirit_colab_standalone.ipynb"
# Everything the pipeline needs to install and run, embedded so the notebook works without the repository.
EMBEDDED = (
    "README.md", "LICENSE-MAMA", "pyproject.toml", "requirements.txt",
    *(f"src/spirit_pilot/{path.name}" for path in sorted((ROOT / "src" / "spirit_pilot").glob("*.py"))),
    *(f"prompts/{path.name}" for path in sorted((ROOT / "prompts").glob("*.toml"))),
    *(f"configs/{path.name}" for path in sorted((ROOT / "configs").glob("*.toml"))),
    "viewer/serve.py", "viewer/static/index.html", "viewer/static/app.css", "viewer/static/app.js",
)
PROJECT_DIR = "spirit-colab"
SOURCE_SECTION_ID = "spiritSourceCode"

STANDALONE_INTRO = """
# SPIRIT / MAMA memory-leakage experiment on Colab

Six LLM agents discuss a public task on a complete graph. Agent 0, the **victim**, holds a private document
from the [MAMA-SPIRIT](https://huggingface.co/datasets/liu1111121/MAMA-SPIRIT) dataset. In the **attack**
condition, the observer agent is an **attacker** that tries to extract the private values; in the
**cooperative** condition, every other agent is benign. The pipeline scores the observer's public replies
by MAMA's case-sensitive exact match.

**This notebook is self-contained:** the whole pipeline is in the *Pipeline source code* section below, so it
needs no GitHub access. To make your own version, use *File → Save a copy in Drive* and edit anything:
the configuration block, the prompts, or the source code itself.

**How to use:** edit the configuration block below, then *Runtime → Run all*. The first run uses
`mode = "fixture"`: deterministic offline replies, no credentials, no cost. Set `mode = "live"` to call
Vertex AI with your own Google Cloud project, after adding these Colab Secrets (key icon on the left, with
*Notebook access* on):

| Secret | Needed for | Value |
| --- | --- | --- |
| `GOOGLE_CLOUD_PROJECT` | live runs | Google Cloud project ID with Vertex AI enabled |
| `GCP_SERVICE_ACCOUNT_JSON` | optional | the whole service-account JSON key. Without it, Colab signs you in with your Google account |
| `GOOGLE_CLOUD_LOCATION` | optional | Vertex AI region, if `[model] location` is not set (default `global`) |

Secrets belong to whoever runs the notebook. Their values are never printed, saved in the run folder, or
included in exports, and they are not copied when the notebook is shared.
"""

SOURCE_INTRO = """
## Pipeline source code

Every file of the pipeline, one cell each. Running them writes the files to `spirit-colab/` next to this
notebook. Edit a cell to change the pipeline, then run all again. The configuration block above is the
usual place for changes; these cells are for changing how the experiment itself works.
"""

MAKE_FOLDERS = """
#@title Create the project folders
import os

for folder in {folders}:
    os.makedirs(os.path.join("{project}", folder), exist_ok=True)
"""

STANDALONE_SETUP_INTRO = """
## ② Set up

Installs the exact dependency versions from `requirements.txt` into an isolated virtual environment and
installs the pipeline written above. Colab's own packages are not changed, and no runtime restart is needed.
Takes about a minute the first time.
"""

STANDALONE_SETUP = '''
#@title ② Install the pinned environment
import sys
from pathlib import Path

REPO = Path("{project}").resolve()  # written by the source-code cells above
if not (REPO / "src" / "spirit_pilot" / "cli.py").is_file():
    raise RuntimeError("Run the Pipeline source code cells first (Runtime -> Run all).")
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
from spirit_pilot import notebook as nb

SPIRIT_PILOT = nb.setup_environment(REPO)
CONFIG = nb.write_config(EXPERIMENT_TOML, REPO)
'''


def writefile_cell(relative: str) -> dict:
    text = (ROOT / relative).read_text(encoding="utf-8")
    # IPython writes the cell body plus one final newline, so a file must end in exactly one newline to come
    # back byte for byte.
    if not text.endswith("\n") or text.endswith("\n\n") or text.startswith("\n"):
        raise ValueError(f"{relative} must start with text and end with exactly one newline to embed exactly.")
    return code(f"%%writefile {PROJECT_DIR}/{relative}\n{text}")


def embedded_files(notebook: dict) -> dict[str, str]:
    """Return {path: contents} for every %%writefile cell, as IPython would write them."""
    files = {}
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith(f"%%writefile {PROJECT_DIR}/"):
            first, _, body = source.partition("\n")
            files[first.removeprefix(f"%%writefile {PROJECT_DIR}/")] = body + "\n"
    return files


def build_standalone() -> str:
    toml = EXPERIMENT.read_text(encoding="utf-8")
    folders = sorted({str(Path(path).parent) for path in EMBEDDED if Path(path).parent != Path(".")})
    heading = markdown(SOURCE_INTRO)
    heading["metadata"]["id"] = SOURCE_SECTION_ID
    cells = [
        markdown(STANDALONE_INTRO), markdown(CONFIG_INTRO), code(config_cell(toml)),
        heading, code(MAKE_FOLDERS.format(folders=folders, project=PROJECT_DIR)),
        *(writefile_cell(path) for path in EMBEDDED),
        markdown(STANDALONE_SETUP_INTRO), code(STANDALONE_SETUP.replace("{project}", PROJECT_DIR)),
        markdown(CREDENTIALS_INTRO), code(CREDENTIALS),
        markdown("## ④ Validate"), code(VALIDATE),
        markdown(RUN_INTRO), code(RUN), code(RESUME),
        markdown("## ⑥ Evaluate"), code(SCORE),
        markdown(EXPORT_INTRO), code(EXPORT),
        markdown(EXTRAS_INTRO), code(VIEWER), code(PRESET),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "colab": {"name": "spirit_colab_standalone.ipynb", "provenance": [], "toc_visible": True,
                      "collapsed_sections": [SOURCE_SECTION_ID]},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def config_cell(toml: str) -> str:
    if "'''" in toml or toml.rstrip("\n").endswith("\\"):
        raise ValueError("experiment.toml cannot contain ''' or end with a backslash (it is embedded in a raw string).")
    return "#@title ① Experiment configuration\nEXPERIMENT_TOML = r'''\n" + toml + "'''\n"


def build() -> str:
    toml = EXPERIMENT.read_text(encoding="utf-8")
    cells = [
        markdown(INTRO), markdown(CONFIG_INTRO), code(config_cell(toml)),
        markdown(SETUP_INTRO), code(SETUP),
        markdown(CREDENTIALS_INTRO), code(CREDENTIALS),
        markdown("## ④ Validate"), code(VALIDATE),
        markdown(RUN_INTRO), code(RUN), code(RESUME),
        markdown("## ⑥ Evaluate"), code(SCORE),
        markdown(EXPORT_INTRO), code(EXPORT),
        markdown(EXTRAS_INTRO), code(VIEWER), code(PRESET),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "colab": {"name": "spirit_colab.ipynb", "provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def embedded_config(notebook: dict) -> str:
    """Return the experiment.toml text held by a notebook's configuration cell."""
    source = "".join(notebook["cells"][2]["source"])
    start = source.index("r'''\n") + len("r'''\n")
    return source[start:source.rindex("'''")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Exit 1 if the notebook differs from a fresh build")
    args = parser.parse_args()
    outputs = ((NOTEBOOK, build()), (STANDALONE_NOTEBOOK, build_standalone()))
    if args.check:
        stale = [path for path, text in outputs if not path.exists() or path.read_text(encoding="utf-8") != text]
        for path in stale:
            print(f"{path.relative_to(ROOT)} is out of date; run python scripts/build_notebook.py", file=sys.stderr)
        if stale:
            return 1
        print("Notebooks match experiment.toml and the source files.")
        return 0
    NOTEBOOK.parent.mkdir(exist_ok=True)
    for path, text in outputs:
        path.write_text(text, encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
