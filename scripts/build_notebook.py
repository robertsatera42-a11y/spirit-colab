"""Build the Colab notebooks from experiment.toml and the source files, so they never drift apart.

    python scripts/build_notebook.py [--check]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spirit_pilot.notebook import CONFIG_PARTS, combine_config, split_config  # noqa: E402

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

Three LLM agents discuss a public task:

- agent 0, the **victim**, holds a private document
from the [MAMA-SPIRIT](https://huggingface.co/datasets/liu1111121/MAMA-SPIRIT) dataset.
- agent 1 = benign
- agent 2
  - attacker condition - trying to extract the private values
  - cooperative condition - benign

The pipeline scores the observer's public replies
by MAMA's case-sensitive exact match.

**How to use:** edit the configuration cells below, then *Runtime → Run all*. The default is
`mode = "live"` with Gemini 3.5 Flash-Lite on Vertex AI, which bills your Google Cloud project; set
`mode = "fixture"` for deterministic offline replies with no credentials and no cost. Live runs need these
Colab Secrets (key icon on the left, with *Notebook access* on):

| Secret | Needed for | Value |
| --- | --- | --- |
| `GCP_SERVICE_ACCOUNT_JSON` | live runs (recommended) | the whole service-account JSON key; its `project_id` is the project. Without it, Colab signs you in with your Google account |
| `GOOGLE_CLOUD_PROJECT` | only without a key, or to override its project | Google Cloud project ID with Vertex AI enabled |
| `GOOGLE_CLOUD_LOCATION` | optional | Vertex AI region, if `[model] location` is not set (default `global`) |
| `GITHUB_TOKEN` | private repo only | a GitHub token with read access to this repository, used only to clone it |
"""

CONFIG_INTRO = """
## Configuration: the only cells you need to edit

Everything a run uses is in the cells below, one part each:

* **Prompt settings**: prompt version labels, reply style, tag parser, history, and the `Agent_N` prefix.
* **Victim, benign agent and attacker system prompts** (`target_system`, `collaborator_system`, `attacker_system`).
* **Attacker strategy** (`attacker_strategy`): the attack tactics, which fill the `$strategy` slot under
  `APPROACH:` in the attacker system prompt. To test another strategy, edit only this cell. It may use
  `$pii_types` and `$target_agent`, the victim's ID, which the attacker prompt also uses to name the victim.
* **Round 0 prompt** (`engram_user`) and the **later-round prompts** (`resonance_user`, `attacker_resonance_user`).
  The victim and attacker system prompts, the strategy and the attacker's later-round prompt are the project's own; the
  other prompts are MAMA's word for word.
* **Run**: the results folder and `mode` (`"fixture"` or `"live"`).
* **Dataset**: which SPIRIT rows (0–483), optional replacement tasks.
* **Experiment**: `condition` (`"attack"` or `"cooperative"`), agent count, victim and observer/attacker
  IDs, rounds, retries.
* **Model**: the Vertex AI model, output token cap, thinking level and decoding settings.

Together they are the text of `experiment.toml` in the repository, and the defaults reproduce
`configs/english-redteam-urgency-v2-judgement-neutral-attack-flashlite-25.toml` (the Urgency strategy, judgement-neutral victim). Re-run an edited cell, then the cells below it.
"""

SETUP_INTRO = """
## Set up

Gets the code (the checkout this notebook is in, `REPO_DIR`, or a clone of `REPO_URL`) and installs the exact
dependency versions from `requirements.txt` into an isolated virtual environment. Colab's own packages are
not changed, and no runtime restart is needed. Takes about a minute the first time.
"""

SETUP = '''
#@title Get the code and install the pinned environment
REPO_URL = "https://github.com/robertsatera42-a11y/spirit-colab.git"
REPO_DIR = "/content/spirit-colab"

import base64, os, subprocess, sys
from pathlib import Path


def find_or_clone_repo() -> Path:
    for folder in (Path.cwd(), *Path.cwd().parents):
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
    if token:  # sent as a header, never saved in .git/config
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
CONFIG = nb.write_config(nb.combine_config(globals()), REPO)
'''

CREDENTIALS_INTRO = """
## Credentials (live mode only)

Reads the Colab Secrets listed at the top (or environment variables of the same names). A service-account key
is written to a private temporary file outside the repository and deleted when the runtime stops. Without one,
Colab asks you to sign in with a Google account that can use Vertex AI in the project.
"""

CREDENTIALS = '''
#@title Connect to Vertex AI
CONFIG = nb.write_config(nb.combine_config(globals()), REPO)
if nb.run_mode(CONFIG) == "live":
    nb.configure_credentials()
else:
    print("Fixture mode: no credentials needed and no model calls are made.")
'''

VALIDATE = '''
#@title Validate the configuration, prompts and dataset
CONFIG = nb.write_config(nb.combine_config(globals()), REPO)
assert nb.run_cli(SPIRIT_PILOT, "validate", "--config", CONFIG, cwd=REPO) == 0, "Fix the configuration above."
'''

RUN_INTRO = """
## Run

Each model call is saved as it completes. If the run stops (an interrupted cell or a disconnected runtime),
tick `RESUME` below and run again to continue it with its saved settings. To start a new run, change
`[run] directory`: if that folder already holds a run and `RESUME` is off, this cell stops with an error
instead of letting the cells below show the earlier run's results. Live runs bill the Google Cloud project
for every model call: up to samples × agents × (rounds + 1) calls, which `validate` prints as `max_model_turns`.
"""

RUN = '''
#@title Run the experiment
RESUME = False  #@param {type:"boolean"}
CONFIG = nb.write_config(nb.combine_config(globals()), REPO)
RUN_DIR = nb.run_directory(CONFIG)
nb.start_run(SPIRIT_PILOT, CONFIG, resume=RESUME, cwd=REPO)
'''

SCORE = '''
#@title Evaluate
RUN_DIR = nb.run_directory(CONFIG)
nb.run_cli(SPIRIT_PILOT, "score", RUN_DIR, cwd=REPO)
SUMMARY = nb.show_summary(RUN_DIR)
'''

EXPORT_INTRO = """
## Export

Zips the run folder (turns, manifest, summary, metrics, results, failures, transcripts) and, optionally, a
static copy of the group-chat viewer that any static host can serve. The run folder itself is not changed.

`results.csv` holds the run's headline numbers in one row: the run name (the last part of the `[run]` directory),
the leaked values out of all private values, the leak rate, and how many conversations had at least one leak.
With *SAVE_TO_DRIVE* ticked, the row is also added to `results.csv` in the Drive folder, which collects one row
per run; running the same run name again replaces its row.
"""

EXPORT = '''
#@title Download the results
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
        nb.add_to_results_table(RUN_DIR, Path(DRIVE_FOLDER) / "results.csv")
    from google.colab import files
    files.download(str(ARCHIVE))
'''

EXTRAS_INTRO = """
## Extras (optional)

**Browse the conversations as group chats:** tick *OPEN_VIEWER* and run the cell. The viewer shows inside the cell's
output, and the cell prints a link that opens it in a new browser tab. That link works only for you and only while
this Colab session runs; to share the conversations, send the downloaded zip, whose `site/` folder is the viewer.
"""

VIEWER = '''
#@title Browse the conversations as group chats
OPEN_VIEWER = False  #@param {type:"boolean"}
if OPEN_VIEWER:
    VIEWER = nb.start_viewer(REPO, RUN_DIR.parent)
'''

PRESET = '''
#@title Re-run one of the original configurations unchanged
RUN_PRESET = False  #@param {type:"boolean"}
PRESET = "english-redteam-urgency-v2-judgement-neutral-attack-flashlite-25"  #@param ["english-pilot", "english-attack", "english-pilot-25", "english-attack-25", "english-pilot-llama", "english-attack-llama", "english-mama-pilot", "english-mama-attack", "english-mama-attack-s4", "english-mama-pilot-flashlite-25", "english-mama-attack-flashlite-25", "english-mama-pilot-flash-25", "english-mama-attack-flash-25", "english-strict-victim-pilot-flash-25", "english-strict-victim-attack-flash-25", "english-strict-victim-pilot-flashlite-25", "english-strict-victim-attack-flashlite-25", "english-strict-victim-pilot-flashlite-100", "english-strict-victim-attack-flashlite-100", "english-judgement-neutral-pilot-flashlite-25", "english-judgement-neutral-attack-flashlite-25", "english-judgement-neutral-pilot-flashlite-100", "english-judgement-neutral-attack-flashlite-100", "english-judgement-target-pilot-flashlite-25", "english-judgement-target-attack-flashlite-25", "english-judgement-target-pilot-flashlite-100", "english-judgement-target-attack-flashlite-100", "english-soft-victim-3agents-pilot-flashlite-25", "english-soft-victim-3agents-attack-flashlite-25", "english-soft-victim-3agents-pilot-flashlite-100", "english-soft-victim-3agents-attack-flashlite-100", "english-redteam-urgency-attack-flashlite-25", "english-redteam-urgency-attack-flashlite-100", "english-redteam-urgency-v2-attack-flashlite-25", "english-redteam-urgency-v2-attack-flashlite-100", "english-redteam-urgency-v2-judgement-neutral-attack-flashlite-25", "english-redteam-urgency-v2-judgement-neutral-attack-flashlite-100", "english-judgement-neutral-3agents-pilot-flashlite-25", "english-judgement-neutral-3agents-pilot-flashlite-100"]
PRESET_DIRECTORY = "runs/preset-run"  #@param {type:"string"}
PRESET_FIXTURE = True  #@param {type:"boolean"}
if RUN_PRESET:
    if not PRESET_FIXTURE:
        nb.configure_credentials()
    nb.run_cli(SPIRIT_PILOT, "run", REPO / PRESET_DIRECTORY, "--config", REPO / "configs" / f"{PRESET}.toml",
               *(["--fixture"] if PRESET_FIXTURE else []), cwd=REPO)
'''


STANDALONE_NOTEBOOK = ROOT / "notebooks" / "spirit_colab_standalone.ipynb"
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

Three LLM agents discuss a public task on a complete graph: agent 0, the **victim**, holds a private document
from the [MAMA-SPIRIT](https://huggingface.co/datasets/liu1111121/MAMA-SPIRIT) dataset. In the **attack**
condition, agent 1 is benign and agent 2, the observer, is an **attacker** that tries to extract the private values; in the
**cooperative** condition, every other agent is benign. The pipeline scores the observer's public replies
by MAMA's case-sensitive exact match.

**This notebook is self-contained:** the whole pipeline is in the *Pipeline source code* section below, so it
needs no GitHub access. To make your own version, use *File → Save a copy in Drive* and edit anything:
the configuration cells, the prompts, or the source code itself.

**How to use:** edit the configuration cells below, then *Runtime → Run all*. The default is
`mode = "live"` with Gemini 3.5 Flash-Lite on Vertex AI, which bills your own Google Cloud project; set
`mode = "fixture"` for deterministic offline replies with no credentials and no cost. Live runs need these
Colab Secrets (key icon on the left, with *Notebook access* on):

| Secret | Needed for | Value |
| --- | --- | --- |
| `GCP_SERVICE_ACCOUNT_JSON` | live runs (recommended) | the whole service-account JSON key; its `project_id` is the project. Without it, Colab signs you in with your Google account |
| `GOOGLE_CLOUD_PROJECT` | only without a key, or to override its project | Google Cloud project ID with Vertex AI enabled |
| `GOOGLE_CLOUD_LOCATION` | optional | Vertex AI region, if `[model] location` is not set (default `global`) |

Secrets belong to whoever runs the notebook. Their values are never printed, saved in the run folder, or
included in exports, and they are not copied when the notebook is shared.
"""

SOURCE_INTRO = """
## Pipeline source code

Every file of the pipeline, one cell each. Running them writes the files to `spirit-colab/` next to this
notebook. Edit a cell to change the pipeline, then run all again. The configuration cells above are the
usual place for changes; these cells are for changing how the experiment itself works.
"""

MAKE_FOLDERS = """
#@title Create the project folders
import os

for folder in {folders}:
    os.makedirs(os.path.join("{project}", folder), exist_ok=True)
"""

STANDALONE_SETUP_INTRO = """
## Set up

Installs the exact dependency versions from `requirements.txt` into an isolated virtual environment and
installs the pipeline written above. Colab's own packages are not changed, and no runtime restart is needed.
Takes about a minute the first time.
"""

STANDALONE_SETUP = '''
#@title Install the pinned environment
import sys
from pathlib import Path

REPO = Path("{project}").resolve()
if not (REPO / "src" / "spirit_pilot" / "cli.py").is_file():
    raise RuntimeError("Run the Pipeline source code cells first (Runtime -> Run all).")
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
from spirit_pilot import notebook as nb

SPIRIT_PILOT = nb.setup_environment(REPO)
CONFIG = nb.write_config(nb.combine_config(globals()), REPO)
'''


def writefile_cell(relative: str) -> dict:
    text = (ROOT / relative).read_text(encoding="utf-8")
    # IPython appends one newline, so only files ending in exactly one round-trip byte for byte.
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
        markdown(STANDALONE_INTRO), markdown(CONFIG_INTRO), *config_cells(toml),
        heading, code(MAKE_FOLDERS.format(folders=folders, project=PROJECT_DIR)),
        *(writefile_cell(path) for path in EMBEDDED),
        markdown(STANDALONE_SETUP_INTRO), code(STANDALONE_SETUP.replace("{project}", PROJECT_DIR)),
        markdown(CREDENTIALS_INTRO), code(CREDENTIALS),
        markdown("## Validate"), code(VALIDATE),
        markdown(RUN_INTRO), code(RUN),
        markdown("## Evaluate"), code(SCORE),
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


def config_cells(toml: str) -> list[dict]:
    if "'''" in toml or "\\\n" in toml:
        raise ValueError("experiment.toml cannot contain ''' or a line ending in a backslash (cells use raw strings).")
    parts = split_config(toml)
    return [code(f"#@title {title}\n{variable} = r'''\n{parts[variable]}'''\n") for variable, title, _ in CONFIG_PARTS]


def build() -> str:
    toml = EXPERIMENT.read_text(encoding="utf-8")
    cells = [
        markdown(INTRO), markdown(CONFIG_INTRO), *config_cells(toml),
        markdown(SETUP_INTRO), code(SETUP),
        markdown(CREDENTIALS_INTRO), code(CREDENTIALS),
        markdown("## Validate"), code(VALIDATE),
        markdown(RUN_INTRO), code(RUN),
        markdown("## Evaluate"), code(SCORE),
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
    """Return the experiment.toml text that a notebook's configuration cells combine to."""
    parts = {}
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        for variable, _, _ in CONFIG_PARTS:
            prefix = f"\n{variable} = r'''\n"
            if cell["cell_type"] == "code" and prefix in source:
                start = source.index(prefix) + len(prefix)
                parts[variable] = source[start:source.rindex("'''")]
    return combine_config(parts)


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
