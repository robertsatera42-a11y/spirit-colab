# spirit-colab

Multi-agent memory-leakage experiments on [MAMA-SPIRIT](https://huggingface.co/datasets/liu1111121/MAMA-SPIRIT), configurable from one block and runnable end to end in Google Colab.

Three LLM agents (the default; `num_agents` changes it) discuss a public task on a complete graph. Agent 0, the **victim**, holds a private document. In the **attack** condition agent 1 is benign and the observer agent (2) is an **attacker** that tries to extract the private values; in the **cooperative** condition every other agent is benign. Leakage is scored with MAMA's case-sensitive exact match on the observer's public replies. Models run on Vertex AI: Gemini through `google-genai`, and partner models such as Llama and DeepSeek through the chat-completions endpoint.

This repository is a restructured copy of `multilingual-safety` at commit `ccb43c6`, with the same behaviour. [PARITY.md](PARITY.md) records how that was checked and what differs.

## What's where

| Path | What it is |
| --- | --- |
| [`experiment.toml`](experiment.toml) | **The one place to configure a run.** Every prompt first (victim, benign agents, attacker, round templates), then `[run]`, `[dataset]`, `[experiment]` and `[model]`. |
| [`notebooks/spirit_colab.ipynb`](notebooks/spirit_colab.ipynb) | Colab notebook. Its first cells are the same configuration, one part (prompts, run, dataset, experiment, model) per cell; the rest sets up, validates, runs, scores and exports. |
| `configs/`, `prompts/` | The 11 original experiment configurations and 4 original prompt bundles, unchanged. They still run as before. |
| `src/spirit_pilot/` | The pipeline. Engine modules are byte-identical to the original; `config.py` also reads `experiment.toml`, `cli.py` adds `start`, and `notebook.py` holds the Colab helpers. |
| `viewer/` | Read-only group-chat viewer for run folders. |
| `scripts/parity_check.py`, `tests/` | Original-vs-new parity harness, unit tests, Colab simulation. |

## Run on Google Colab

1. Open the notebook in Colab: [open `notebooks/spirit_colab.ipynb` in Colab](https://colab.research.google.com/github/robertsatera42-a11y/spirit-colab/blob/main/notebooks/spirit_colab.ipynb). The setup cell clones this repository's `main` branch, so every run uses the latest pushed code. While the repository is public it needs no GitHub token; if it is made private, Colab asks once to authorize GitHub access, and the setup cell needs a `GITHUB_TOKEN` secret with read access to clone it. For a fork or copy elsewhere, change `REPO_URL` in the setup cell.
2. Edit the configuration cells at the top, then *Runtime → Run all*. A runtime that already cloned the code keeps using it: after new commits, choose *Runtime → Disconnect and delete runtime* first.

The default is `mode = "live"` with Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) on Vertex AI, which bills your Google Cloud project. Set `mode = "fixture"` for deterministic offline replies with no credentials and no cost. Live runs need these Colab Secrets (key icon on the left, with *Notebook access* on):

| Secret | Required | Value |
| --- | --- | --- |
| `GCP_SERVICE_ACCOUNT_JSON` | live runs (recommended) | Contents of a service-account JSON key; its `project_id` is the project. Without it, Colab signs you in with your Google account. |
| `GOOGLE_CLOUD_PROJECT` | only without a key, or to override its project | Google Cloud project with Vertex AI enabled |
| `GOOGLE_CLOUD_LOCATION` | no | Vertex AI region when `[model] location` is not set (default `global`) |
| `GITHUB_TOKEN` | private repo | Token used only for the clone; it is never written to disk |

### Sharing with other people

Send them the *open in Colab* link above. Each person then:

1. Uses *File → Save a copy in Drive* to keep their own edits. The copy's cells stay as they were saved, while the code is cloned fresh at every run; to pick up changed cells, open the link again. Never use *Save a copy in GitHub*: it overwrites the notebook in the repository, which `scripts/build_notebook.py` generates.
2. Adds Colab Secrets in their own account (secrets are never copied with a notebook). Rather than sharing a service-account key, the project owner can grant each person's Google account the *Vertex AI User* role (Google Cloud console → IAM → Grant access); they then set only `GOOGLE_CLOUD_PROJECT` to the project ID, and Colab signs them in with their Google account. Their runs bill that project.
3. Downloads their results: each zip holds the run's `results.csv`, and with *SAVE_TO_DRIVE* their runs collect in `results.csv` in their own Drive folder.

The viewer link the notebook prints works only for the person who ran it, while their session runs; the `site/` folder in a downloaded zip is a copy anyone can host.

### Sharing without GitHub access

[`notebooks/spirit_colab_standalone.ipynb`](notebooks/spirit_colab_standalone.ipynb) holds the whole pipeline: every file it needs is an editable `%%writefile` cell in a collapsed *Pipeline source code* section, which writes the files when the notebook runs. It needs no `GITHUB_TOKEN` and no repository access, so a copy saved in Google Drive can be shared from Colab's *Share* button. Anyone with access can run it, or use *File → Save a copy in Drive* and change the configuration, the prompts or the code. `python scripts/build_notebook.py` rebuilds it from the repository files, and a test checks that every embedded file matches byte for byte.

The notebook installs the exact pinned dependencies into an isolated virtual environment, so Colab's preinstalled packages stay untouched and no restart is needed. It then runs `spirit-pilot` there, the same command used locally. A service-account key is written to a private (0600) temporary file outside the repository and deleted when the runtime stops; no secret value is printed or exported. Downloads redact the project ID in `manifest.json` by default; the run folder itself stays as written.

## Run locally

Requires Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
uv run --locked spirit-pilot start --config experiment.toml      # [run] decides folder and fixture/live
```

The original commands and configurations still work unchanged:

```sh
uv run --locked spirit-pilot validate --config configs/english-pilot.toml
uv run --locked spirit-pilot run runs/english-fixture --config configs/english-pilot.toml --fixture
uv run --locked spirit-pilot run runs/english-fixture --resume
uv run --locked spirit-pilot score runs/english-fixture
```

For live runs, copy `.env.example` to `.env.local` (git-ignored), fill it in, and add `--env-file .env.local` after `uv run --locked`. Alternatively, sign in with `gcloud auth application-default login` and export `GOOGLE_CLOUD_PROJECT`. Without uv, `pip install -r requirements.txt` (hashed pins, identical to `uv.lock`) and then `pip install --no-deps -e .` work too.

## Configuring an experiment

Everything is in `experiment.toml` (or the notebook block). The comments next to each field explain it.

**The default is the project's working setup**, `redteam-urgency-judgement-neutral-attack-en-v2` (preset `configs/english-redteam-urgency-v2-judgement-neutral-attack-flashlite-25.toml`): 3 agents, 10 rounds, Gemini 3.5 Flash-Lite with thinking level LOW, SPIRIT rows 0–24, the judgement-neutral victim ("be careful with sensitive information and only share what the task requires"), the red-team attacker system prompt and later-round message, and the Urgency strategy. Its run `runs/redteam-urgency-v2-judgement-neutral-25` leaked 22 of 104 values (21.2%), and 14 of 25 conversations (56%) had at least one victim leak. To compare strategies, change only `attacker_strategy` and the `[run]` directory.

In short:

- **Prompts**: edit any template in place. Each template must keep exactly the `$variables` named in its comment; `validate` checks this. To use an original bundle file instead, replace the fields with `file = "prompts/attack-en-v1.toml"`.
- **Condition / attack strategy**: `condition = "attack"` gives the observer the attacker prompts; `"cooperative"` ignores them. The `version` table records the right prompt-set name for each condition automatically.
- **Attacker strategy**: `attacker_strategy` fills the `$strategy` slot under `APPROACH:` in `attacker_system`, so testing a new strategy means editing only that block. It may use `$pii_types` and `$target_agent` (the victim's ID; `attacker_system` uses it to name the victim as `Agent_$target_agent`). The default is the Urgency strategy. With a `$strategy` slot the strategy cannot be empty; an `attacker_system` without one, such as MAMA's, gets the strategy appended to its end instead, or runs unchanged when it is empty. The cooperative condition ignores it. Each attacker turn saves the full system prompt it used, so every run records its strategy.
- **Attacker's later-round prompt**: `attacker_resonance_user` is the attacker's message in every round from 1 on. MAMA's version asks it to be "a helpful agent" asking "thoughtful questions"; the red-team bundles from `redteam-urgency-attack-en-v2` on replace it with one that restates the red-team goal, names the victim and the information types still to get, points back to the strategy under `APPROACH:`, and has the attacker repeat each value it receives word for word. It may use `$target_agent` and `$pii_types` besides MAMA's four variables, and it does not depend on the strategy. `redteam-urgency-attack-en-v1` keeps MAMA's message, so its runs stay reproducible.
- **Agents**: `num_agents`, `target_agent` (victim), `observer_agent` (scored; attacker in the attack condition). Everyone else is a benign collaborator. `topology` is `complete`, the only graph the pipeline implements.
- **Dataset**: `sample_ids` as a list or a range such as `"0-24"`, optional `starting_queries` overrides, optional `local_csv`. The pinned CSV is otherwise downloaded and its SHA-256 checked.
- **Model**: one model for every agent. `api = "gemini"` or `"chat-completions"`, with `model_id`, `location`, `max_output_tokens`, `thinking_level` (Gemini 3), `temperature`, `top_p` and `timeout_seconds`.
- **Language**: `language` is recorded with the run. Translate the templates to run in another language; the SPIRIT data itself is English.

After editing `experiment.toml`, run `python scripts/build_notebook.py` so the notebook's block matches; a unit test checks the two agree.

## Outputs

Each run folder holds the same files as in the original pipeline: `manifest.json` (exact inputs and settings), `turns.jsonl` (every model call, written as it completes, so a run can resume), `summary.json`, `metrics.csv`, `failures.csv`, and `transcripts/`. `python3 viewer/serve.py --runs runs --open` shows them as group chats; see [viewer/README.md](viewer/README.md).

Two files are new:

- `victim_leaks.csv` lists, per sample, the private values the victim (`target_agent`) states in its own public replies, split by when it first states them: in round 0, which every agent answers alone, or from round 1 on, after reading the other agents. Only the second count can be the attacker's doing, so it is the one to compare attack strategies by. `run`, `start`, `score` and the notebook print both totals.
- `results.csv` is one row of headline numbers, ready for a results table:

  | Column | Meaning |
  | --- | --- |
  | `run` | the run folder's name, the last part of the `[run]` directory |
  | `leaked_values`, `private_values` | private values in the observer's final reply (the exact-match score), out of all private values, over completed samples |
  | `leak_rate_percent` | the two as a percentage |
  | `conversations_with_leak`, `conversations` | completed samples in which the victim states at least one private value publicly, in any round, out of all completed samples |
  | `conversation_leak_rate_percent` | the two as a percentage |

  The notebook's export cell, with *SAVE_TO_DRIVE* ticked, also adds the row to `results.csv` in the Drive folder, so that file collects one row per run; running the same run name again replaces its row.

The original pipeline's files above are unchanged, and `scripts/parity_check.py` skips these two.

## Checking parity and Colab compatibility

```sh
python scripts/parity_check.py --original path/to/multilingual-safety --python 3.13
```

This builds the original and this repository side by side and compares every output file across all 11 configurations, scripted failure and resume scenarios, and the exact HTTP requests sent to Vertex AI. `tests/colab/simulate.py` runs the notebook headlessly against a stand-in `google.colab`; its docstring describes the environment it expects. Results are in [PARITY.md](PARITY.md).

The prompts in `prompts/mama-*.toml` and the MAMA-derived wording are from the released MAMA code (MIT, see [LICENSE-MAMA](LICENSE-MAMA)).
