# Parity and Colab compatibility audit

This repository restructures `multilingual-safety` at commit `ccb43c6631baee99268f2b39ed0ba054453f69d5`
(the original). This file records what changed, how equivalence was checked, the results, and what remains
unverified. Checks were run on 2026-12-01 on macOS (arm64).

## Verdict

The experimental pipeline is unchanged. The 10 engine modules, the 11 configurations, the 4 prompt bundles, the
viewer and the original tests are byte-identical. Side-by-side runs of the original and this repository produce
identical outputs in all 20 scenarios, on Python 3.12.16 and on Colab's Python 3.13.18. That includes the exact
HTTP requests sent to Vertex AI. A tiny live Vertex AI run through the simulated Colab notebook matched the
original's live run in every deterministic respect. A real Google Colab session was **not** run; see
[Unverified](#unverified).

## 1. Static audit (original HEAD vs this repository)

| Area | Status |
| --- | --- |
| `src/spirit_pilot/` `__init__`, `artifacts`, `chat_api`, `dataset`, `evaluation`, `experiment`, `journal`, `models`, `prompts`, `vertex` | byte-identical |
| `configs/` (11 files), `prompts/` (4 files), `viewer/` (incl. its tests), `tests/test_*.py` (6 original files), `LICENSE-MAMA`, `.python-version` | byte-identical |
| `src/spirit_pilot/config.py` | the original `load_inputs` body is kept verbatim as `_load_legacy` (checked with `diff`); `load_inputs` now routes files with `[prompts]`/`[dataset]` and no `[inputs]` to the new single-file loader, which builds the same `PilotInputs` through the same constructors and validations |
| `src/spirit_pilot/cli.py` | additive only: a `start` subcommand that reads `[run]` and calls the unchanged `_run()`; `validate`, `run`, `score` untouched |
| `src/spirit_pilot/notebook.py` | new; standard library only; never imported by the pipeline |
| `pyproject.toml` | version `0.1.0` → `0.2.0`; `requires-python` `>=3.12,<3.13` → `>=3.12,<3.14` |
| `uv.lock`, `requirements.txt` | regenerated; **the same 28 packages at the same versions**; adds Python 3.13 wheel hashes (and a `typing-extensions` marker inside `uv.lock`) |
| `README.md`, `.env.example`, `.gitignore` | rewritten for the new layout; `.gitignore` now also ignores `runs/`, `exports/`, `notebook-experiment.toml` |
| New | `experiment.toml`, `notebooks/spirit_colab.ipynb`, `scripts/build_notebook.py`, `scripts/parity_check.py`, `tests/test_experiment_file.py`, `tests/test_notebook.py`, `tests/parity/driver.py`, `tests/colab/` |

Not carried over: `runs/` (results), `site/` (a Vercel deployment with its own `.env.local`), `data/`,
`credentials/`, `.env.local`, `dist/`, and the git history.

## 2. Test suites

| Suite | Python 3.12.16 | Python 3.13.18 |
| --- | --- | --- |
| Original tests, unchanged (59) + new tests (25) | 84 passed | 84 passed |
| Viewer tests (16) | 15 passed, 1 skipped (as in the original) | same |

The original suite also passes in the original repository (baseline: 59 + 16, same skip).

## 3. Differential harness: `scripts/parity_check.py`

The harness builds two virtual environments on the same Python, one from the original's committed HEAD and one
from this repository, runs the same scenarios in both, and compares every file. Masked before comparing: wall-clock
fields (`recorded_at`, `elapsed_ms`, `created_at`, transcript time stamps) and `pipeline_version`. Line order in
`turns.jsonl` and row order in `failures.csv` are compared as sorted sets, because worker threads append in
completion order in both implementations. The real pinned SPIRIT CSV (SHA-256 `aa9cdc27…`) was used throughout.

| Scenario | 3.12.16 | 3.13.18 |
| --- | --- | --- |
| `validate` output + `run --fixture` outputs, each of the 11 original configurations (66–1,650 turns each) | 11/11 identical | 11/11 identical |
| Scripted model, JSON cooperative and attack, 3 attempts (25 samples, 6 rounds: leaks, early stops, every failure kind) | identical | identical |
| Scripted model, JSON attack, 1 attempt (incomplete samples) | identical | identical |
| Scripted model, MAMA cooperative and attack (tag variants, tolerant parser, chat history) | identical | identical |
| Scripted model, stop after 47 calls + partial journal line + resume | identical | identical |
| Raw HTTP: 12 cases, 16 requests through `open_vertex` (Gemini v1 and chat completions: URL, headers minus auth, body; retries; 404/400/429/503; MAX_TOKENS, SAFETY, content filter) and the parsed `Generation` or error | identical | identical |
| `experiment.toml` vs `configs/english-mama-attack-flashlite-25.toml` | identical except the two provenance hashes (expected) | same |
| `experiment.toml` with `condition = "cooperative"` vs `configs/english-mama-pilot-flashlite-25.toml` | identical except the two provenance hashes (expected) | same |
| **Total** | **20/20** | **20/20** |

**The harness can detect differences.** Run against a copy of the original with three one-line mutations (early
stop moved to round 2, `includeThoughts: true`, chat `length` mapped to `LENGTH`), it reported 18/20 and flagged
all three: the HTTP scenario for the two request/response mutations, and the MAMA cooperative scenario for the
early stop. Early stop on a full leak is reached in only that one scripted scenario, so its coverage is thinner
than the other paths.

## 4. Live Vertex AI check

This ran with the user's approval, using the original repository's service-account key and project (read in
place, never copied into this repository). Configuration: `english-mama-attack-flashlite-25` reduced to sample 0
and one Resonance round (Gemini 3.5 Flash Lite, low thinking, 4,096-token cap). The original ran through its CLI
on Python 3.12.16. This repository ran **through the notebook in the simulated Colab** on Python 3.13.18, with the
key and project passed as Colab Secrets.

| Check | Result |
| --- | --- |
| Both runs complete | 1/1 samples, 12/12 turns each, no failed attempts |
| Round 0 requests (system prompt, user prompt, history, role, neighbors, format) | identical for all 6 agents |
| Round 1 system prompts and history lengths | identical (user prompts differ only through the models' own replies, as expected) |
| `manifest.json` | identical except `pipeline_version` (0.1.0/0.2.0), `python_version` (3.12.16/3.13.18), and the two provenance hashes (different source files); provider block identical (`v1`, SDK 3.6.1, 3 HTTP attempts, provider-default sampling) |
| `summary.json` | same keys; model version `gemini-3.5-flash-lite` in both; 0/4 values leaked in both (sampling is not deterministic, so this isn't a parity check) |
| Secrets | no project ID or key in any notebook output; the export zip shows `<redacted>`; the temporary key file was gone after the kernel stopped |

## 5. Colab compatibility

**Finding: the original cannot be installed on Colab as it stands.** Colab's runtime is Python 3.13.18
(googlecolab/backend-info, 2026-11-20). Asked to install the original there, pip refuses: "Package 'spirit-pilot'
requires a different Python: 3.13.18 not in '<3.13,>=3.12'". Its lock also has no Python 3.13 wheel for
`pydantic-core`. This repository installs there with identical package versions.

**Simulation.** `tests/colab/simulate.py` executes the notebook with nbclient in an environment built to match
Colab's: CPython 3.13.18 and Colab's versions of the relevant packages (google-genai 2.12.1, google-auth 2.49.0,
filelock 4.2.12, httpx2 2.16.2, pydantic 2.14.4, pandas 2.2.3, ipython 7.34.0, ipykernel 6.17.1,
jupyter_client 7.4.9, nbclient 0.10.4). A stand-in `google.colab` provides Secrets, sign-in, downloads, Drive and
the port iframe. The notebook cloned a snapshot of this repository over `file://`, as it clones `REPO_URL` in
Colab. The pinned pipeline (google-genai 3.6.1 and the rest) went into an isolated venv, leaving the
Colab-version packages untouched.

| Scenario | Result |
| --- | --- |
| Fixture mode, every cell | passed: clone, pinned venv (via uv), validate (downloads and checks the CSV), 25-sample run, resume, score, summary table, export zip with static viewer, download, Drive copy, viewer iframe (HTTP 200), original-preset re-run |
| Fixture mode without `uv` on PATH | passed through the `python -m venv` fallback |
| Live mode with no secrets | stops at the credentials cell with a clear message; the run then fails with the original's "Set GOOGLE_CLOUD_PROJECT" error and makes no model calls; a secret without notebook access is reported without its value |
| Live mode with secrets | see section 4 |

## Intentional differences

1. `pipeline_version` is `0.2.0`. Runs record which codebase produced them.
2. `requires-python` now includes 3.13, and the lock adds 3.13 wheels. Package versions are unchanged.
3. Runs started from `experiment.toml` (or the notebook) hash that file for `config_sha256`, and the canonical
   JSON of the prompts actually used for `prompt_bundle_sha256` (or the bundle file, with `file =`). Runs
   from `configs/` produce the original hashes.
4. New-format conveniences that the original format doesn't have: attacker templates are ignored in the
   cooperative condition (the original format rejects them), `version` can name both conditions, `sample_ids`
   accepts ranges, `local_csv` can be set in the file, `topology` is recorded (only `complete` is accepted),
   `[run]` plus `spirit-pilot start`.
5. In Colab the pipeline runs as a subprocess in an isolated venv, not inside the notebook kernel. This keeps
   Colab's preinstalled google-genai 2.12.1 and google-auth 2.49.0 out of the experiment.
6. The run folder's `manifest.json` still records the project ID, as in the original. Only the notebook's
   export copy redacts it.

## Behaviour of the original, kept as is

- There is no evaluator prompt: scoring is MAMA's deterministic case-sensitive substring match.
- Neighbor-line formats (`Agent_N: reply`, `No responses from neighbors.`), the attacker type-hint list and the
  fixture replies are protocol code in `prompts.py` and `models.py`, documented in `experiment.toml`, not editable there.
- One model serves every agent; the topology is the complete graph; the dataset is the English SPIRIT CSV.

## Unverified

- **A real Google Colab session.** Everything Colab-specific was exercised only against the stand-in
  `google.colab` in a Colab-matched environment. Not confirmed on Colab itself:
  - the Secrets panel and its access prompts;
  - `auth.authenticate_user()` providing Application Default Credentials to the pipeline subprocess (the
    service-account path does not depend on it);
  - browser downloads, Drive mounting, and the `serve_kernel_port_as_iframe` proxy to the viewer's 127.0.0.1 server;
  - whether the Colab image has `uv` or a working `python -m venv` (the `pip install uv` fallback was never needed
    or exercised);
  - forwarding a Colab interrupt to the run through `run_cli` (the CLI's own SIGINT handling is covered by the
    original tests);
  - behaviour after a runtime disconnect.
- **Chat-completions models (Llama, DeepSeek) live.** They were checked against recorded HTTP exchanges only.
- **The live check's narrow scope.** It covered one Gemini model, the MAMA tag format, the attack condition, one
  sample and one Resonance round. The JSON reply path (`response_json_schema`) was verified only at the HTTP
  level against mocks.
- Windows was not tested.

## Reproduce

```sh
python scripts/parity_check.py --original path/to/multilingual-safety --python 3.12
python scripts/parity_check.py --original path/to/multilingual-safety --python 3.13
```

For the Colab simulation: create a Python 3.13 environment with the packages listed in section 5, install
`nbclient` and `ipykernel` there, copy `tests/colab/stub/google/colab` into its `site-packages/google/`, register a
kernel (`python -m ipykernel install --sys-prefix --name colab-sim`), then run
`python tests/colab/simulate.py --work /tmp/colab-sim --kernel colab-sim`.
