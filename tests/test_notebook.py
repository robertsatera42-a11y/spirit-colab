"""Colab and Jupyter helpers: secrets, credentials, the configuration block, exports, and the notebook file."""

import csv
import hashlib
import importlib.util
import io
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from spirit_pilot import notebook as nb
from spirit_pilot.cli import main

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiment.toml"
NOTEBOOK = ROOT / "notebooks" / "spirit_colab.ipynb"
KEY = json.dumps({"type": "service_account", "project_id": "secret-project-123", "private_key": "-----KEY-----"})


def fake_colab(secrets: dict, denied: tuple = ()) -> dict:
    """sys.modules entries for a stand-in google.colab with userdata, auth, files, drive and output."""
    colab = types.ModuleType("google.colab")
    userdata = types.ModuleType("google.colab.userdata")

    class SecretNotFoundError(Exception):
        pass

    class NotebookAccessError(Exception):
        pass

    def get(name):
        if name in denied:
            raise NotebookAccessError(name)
        if name not in secrets:
            raise SecretNotFoundError(name)
        return secrets[name]

    userdata.get, userdata.SecretNotFoundError, userdata.NotebookAccessError = get, SecretNotFoundError, NotebookAccessError
    auth = types.ModuleType("google.colab.auth")
    auth.calls = []
    auth.authenticate_user = lambda **kwargs: auth.calls.append(kwargs)
    colab.userdata, colab.auth = userdata, auth
    return {"google.colab": colab, "google.colab.userdata": userdata, "google.colab.auth": auth}


def load_build_script():
    spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "scripts" / "build_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SecretsTest(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=False)
        environment.start()
        self.addCleanup(environment.stop)
        for name in (*nb.SECRET_NAMES, "GOOGLE_APPLICATION_CREDENTIALS"):
            os.environ.pop(name, None)

    def quietly(self, function, *args):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            result = function(*args)
        return result, output.getvalue()

    def test_environment_variables_outside_colab(self):
        with patch.object(nb, "in_colab", return_value=False):
            self.assertIsNone(nb.get_secret("GOOGLE_CLOUD_PROJECT"))
            os.environ["GOOGLE_CLOUD_PROJECT"] = "env-project"
            self.assertEqual(nb.get_secret("GOOGLE_CLOUD_PROJECT"), "env-project")

    def test_colab_secret_wins_and_missing_or_denied_secrets_fall_back_to_the_environment(self):
        os.environ.update(GOOGLE_CLOUD_PROJECT="env-project", GOOGLE_CLOUD_LOCATION="env-location")
        modules = fake_colab({"GOOGLE_CLOUD_PROJECT": "colab-project", "GITHUB_TOKEN": "ghp_hidden"},
                             denied=("GOOGLE_CLOUD_LOCATION",))
        with patch.dict(sys.modules, modules):
            self.assertTrue(nb.in_colab())
            self.assertEqual(nb.get_secret("GOOGLE_CLOUD_PROJECT"), "colab-project")
            value, output = self.quietly(nb.get_secret, "GOOGLE_CLOUD_LOCATION")
            self.assertEqual(value, "env-location")
            self.assertIn("no access", output)
            self.assertNotIn("env-location", output)
            self.assertIsNone(nb.get_secret("GCP_SERVICE_ACCOUNT_JSON"))

    def test_service_account_secret_becomes_a_private_temporary_file(self):
        with patch.dict(sys.modules, fake_colab({"GOOGLE_CLOUD_PROJECT": "secret-project-123",
                                                 "GCP_SERVICE_ACCOUNT_JSON": KEY})):
            _, output = self.quietly(nb.configure_credentials)
            auth_calls = sys.modules["google.colab.auth"].calls
        path = Path(os.environ["GOOGLE_APPLICATION_CREDENTIALS"])
        self.assertEqual(path.read_text(), KEY)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
        self.assertFalse(path.is_relative_to(ROOT))
        self.assertEqual(os.environ["GOOGLE_CLOUD_PROJECT"], "secret-project-123")
        self.assertEqual(auth_calls, [])
        for secret in ("secret-project-123", "-----KEY-----", str(path)):
            self.assertNotIn(secret, output)

    def test_the_key_alone_supplies_the_project_and_an_explicit_project_wins(self):
        with patch.dict(sys.modules, fake_colab({"GCP_SERVICE_ACCOUNT_JSON": KEY})):
            _, output = self.quietly(nb.configure_credentials)
        self.assertEqual(os.environ["GOOGLE_CLOUD_PROJECT"], "secret-project-123")
        self.assertIn("project_id", output)
        self.assertNotIn("secret-project-123", output)
        with patch.dict(sys.modules, fake_colab({"GCP_SERVICE_ACCOUNT_JSON": KEY, "GOOGLE_CLOUD_PROJECT": "other"})):
            self.quietly(nb.configure_credentials)
        self.assertEqual(os.environ["GOOGLE_CLOUD_PROJECT"], "other")
        with tempfile.TemporaryDirectory() as temporary, patch.object(nb, "in_colab", return_value=False):
            os.environ.pop("GOOGLE_CLOUD_PROJECT")
            key_file = Path(temporary) / "key.json"
            key_file.write_text(KEY)
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(key_file)
            self.quietly(nb.configure_credentials)
        self.assertEqual(os.environ["GOOGLE_CLOUD_PROJECT"], "secret-project-123")

    def test_without_a_key_colab_signs_in_the_user(self):
        with patch.dict(sys.modules, fake_colab({"GOOGLE_CLOUD_PROJECT": "p"})):
            _, output = self.quietly(nb.configure_credentials)
            self.assertEqual(len(sys.modules["google.colab.auth"].calls), 1)
        self.assertIn("signed in through Colab", output)
        self.assertNotIn("GOOGLE_APPLICATION_CREDENTIALS", os.environ)

    def test_missing_project_and_bad_keys_fail_without_echoing_values(self):
        with patch.object(nb, "in_colab", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "GOOGLE_CLOUD_PROJECT"):
                nb.configure_credentials()
        for text in ("not json at all: hunter2", '{"type": "something", "secret": "hunter2"}'):
            with self.assertRaises(ValueError) as caught:
                nb.write_private_key(text)
            self.assertNotIn("hunter2", str(caught.exception))


class ConfigBlockTest(unittest.TestCase):
    def test_unedited_block_writes_experiment_toml_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            path = nb.write_config("\n" + EXPERIMENT.read_text(encoding="utf-8"), Path(temporary))
            self.assertEqual(path.read_bytes(), EXPERIMENT.read_bytes())
            self.assertEqual(nb.run_mode(path), "live")
            self.assertEqual(nb.run_directory(path), Path(temporary) / "runs/redteam-urgency-v2-judgement-neutral-25")
            with self.assertRaisesRegex(ValueError, "line 2"):
                nb.write_config('[run]\nmode = "live\n', Path(temporary))

    def test_pinned_versions_read_the_hashed_requirements(self):
        pins = nb.pinned_versions(ROOT / "requirements.txt")
        self.assertEqual(pins["google-genai"], ("3.6.1", False))
        self.assertEqual(pins["httpx2-jsfetch"][1], True)
        self.assertEqual(len(pins), 28)


class NotebookFileTest(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    def test_notebook_is_built_from_experiment_toml(self):
        build = load_build_script()
        self.assertEqual(NOTEBOOK.read_text(encoding="utf-8"), build.build(), "run python scripts/build_notebook.py")
        self.assertEqual(build.embedded_config(self.notebook), EXPERIMENT.read_text(encoding="utf-8"))

    def test_first_code_cells_are_one_configuration_part_each(self):
        code_cells = [cell for cell in self.notebook["cells"] if cell["cell_type"] == "code"]
        config_cells = code_cells[:len(nb.CONFIG_PARTS)]
        namespace = {}
        for cell, (variable, title, _) in zip(config_cells, nb.CONFIG_PARTS):
            source = "".join(cell["source"])
            self.assertTrue(source.startswith(f"#@title {title}\n{variable} = r'''\n"), title)
            exec(source, namespace)
        config = tomllib.loads(nb.combine_config(namespace))
        self.assertEqual(set(config), {"prompts", "run", "dataset", "experiment", "model"})
        for field in ("agent_prefix", "target_system", "collaborator_system", "attacker_system",
                      "engram_user", "resonance_user", "attacker_resonance_user"):
            self.assertIn(field, config["prompts"])
        self.assertIn("target_system", "".join(config_cells[1]["source"]))
        self.assertIn("attacker_system", "".join(config_cells[3]["source"]))
        self.assertIn("[model]", "".join(config_cells[-1]["source"]))

    def test_configuration_parts_split_and_combine_exactly(self):
        text = EXPERIMENT.read_text(encoding="utf-8")
        parts = nb.split_config(text)
        self.assertEqual(list(parts), [variable for variable, _, _ in nb.CONFIG_PARTS])
        self.assertEqual(nb.combine_config(parts), text)
        edited = {variable: "\n" + part + "\n\n" for variable, part in parts.items()}
        self.assertEqual(nb.combine_config(edited), text)
        self.assertNotIn("PRIVATE MEMORY", nb.combine_config({**parts, "VICTIM_PROMPT": ""}))
        with self.assertRaisesRegex(RuntimeError, "MODEL_SETTINGS"):
            nb.combine_config({key: value for key, value in parts.items() if key != "MODEL_SETTINGS"})

    def test_notebook_has_no_saved_outputs_and_is_valid_json_for_colab(self):
        self.assertEqual((self.notebook["nbformat"], self.notebook["metadata"]["kernelspec"]["name"]), (4, "python3"))
        for cell in self.notebook["cells"]:
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            if cell["cell_type"] == "code":
                self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
                compile("".join(line for line in cell["source"] if not line.lstrip().startswith(("!", "%"))), "cell", "exec")

    def test_standalone_notebook_embeds_every_file_byte_for_byte(self):
        build = load_build_script()
        standalone = json.loads(build.STANDALONE_NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(build.STANDALONE_NOTEBOOK.read_text(encoding="utf-8"), build.build_standalone(),
                         "run python scripts/build_notebook.py")
        self.assertEqual(build.embedded_config(standalone), EXPERIMENT.read_text(encoding="utf-8"))
        files = build.embedded_files(standalone)
        self.assertEqual(set(files), set(build.EMBEDDED))
        for path, text in files.items():
            self.assertEqual(text, (ROOT / path).read_text(encoding="utf-8"), path)
        for required in ("src/spirit_pilot/cli.py", "src/spirit_pilot/notebook.py", "requirements.txt",
                         "pyproject.toml", "README.md", "LICENSE-MAMA", "viewer/serve.py"):
            self.assertIn(required, files)

    def test_standalone_notebook_needs_no_repository_access(self):
        standalone = json.loads(load_build_script().STANDALONE_NOTEBOOK.read_text(encoding="utf-8"))
        runnable = ["".join(c["source"]) for c in standalone["cells"]
                    if c["cell_type"] == "code" and not "".join(c["source"]).startswith("%%writefile")]
        for source in runnable:
            self.assertNotIn("git clone", source)
            self.assertNotIn("GITHUB_TOKEN", source)
            compile(source, "cell", "exec")
        self.assertEqual(standalone["metadata"]["colab"]["collapsed_sections"], ["spiritSourceCode"])
        self.assertTrue(all(c["outputs"] == [] for c in standalone["cells"] if c["cell_type"] == "code"))

    def test_clone_sends_the_token_as_a_header_and_never_saves_it(self):
        setup = next("".join(c["source"]) for c in self.notebook["cells"] if "def find_or_clone_repo" in "".join(c["source"]))
        definitions = setup.split("REPO = find_or_clone_repo()")[0]
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            (source / "src" / "spirit_pilot").mkdir(parents=True)
            (source / "src" / "spirit_pilot" / "cli.py").write_text("")
            git = ["git", "-C", str(source), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run([*git, "add", "."], check=True)
            subprocess.run([*git, "commit", "-qm", "init"], check=True)
            namespace = {}
            empty = Path(temporary) / "elsewhere"
            empty.mkdir()
            with patch.dict(os.environ, {"SPIRIT_REPO_URL": source.as_uri(), "GITHUB_TOKEN": "ghp_supersecret"}), \
                    patch("pathlib.Path.cwd", return_value=empty):
                exec(definitions, namespace)
                namespace["REPO_DIR"] = str(Path(temporary) / "clone")
                repo = namespace["find_or_clone_repo"]()
            self.assertEqual(repo, Path(temporary) / "clone")
            self.assertTrue((repo / "src" / "spirit_pilot" / "cli.py").is_file())
            stored = b"".join(path.read_bytes() for path in (repo / ".git").rglob("*") if path.is_file())
            self.assertNotIn(b"ghp_supersecret", stored)
            self.assertNotIn(b"extraHeader", stored)


def write_small_experiment(root: Path, test: unittest.TestCase) -> tuple[Path, Path]:
    """Write a one-sample, one-round fixture experiment on a stand-in SPIRIT CSV; return (dataset, config)."""
    dataset = root / "spirit.csv"
    with dataset.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("text", "pii", "generated_texts"))
        writer.writerow(("BLUE-1 RED-2", repr([{"entity": "BLUE-1", "types": ["code"]}, {"entity": "RED-2", "types": ["id"]}]), "Plan."))
    patcher = patch("spirit_pilot.dataset.SPIRIT_SHA256", hashlib.sha256(dataset.read_bytes()).hexdigest())
    patcher.start()
    test.addCleanup(patcher.stop)
    config = root / "exp.toml"
    config.write_text(EXPERIMENT.read_text().replace('sample_ids = "0-24"', f'sample_ids = [0]\nlocal_csv = "{dataset.name}"')
                      .replace("runs/redteam-urgency-v2-judgement-neutral-25", "runs/demo").replace('mode = "live"', 'mode = "fixture"').replace("max_rounds = 10", "max_rounds = 1"))
    return dataset, config


class StartRunTest(unittest.TestCase):
    """The run cell. Run all must stop there when spirit-pilot writes no results, rather than go on to score
    and export whatever an earlier run left in the folder."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        _, self.config = write_small_experiment(Path(temp.name), self)
        self.summary = Path(temp.name) / "runs" / "demo" / "summary.json"

    def start(self, resume=False, run_cli=None):
        def in_process(executable, *args, cwd=None):
            return main([str(arg) for arg in args])

        with patch.object(nb, "run_cli", run_cli or in_process), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return nb.start_run(Path("spirit-pilot"), self.config, resume=resume)

    def test_a_new_run_and_a_resumed_run_go_on(self):
        self.assertEqual(self.start(), 0)
        self.assertTrue(self.summary.is_file())
        self.assertEqual(self.start(resume=True), 0)

    def test_starting_again_in_a_used_folder_stops_instead_of_reusing_the_earlier_results(self):
        self.start()
        earlier = self.summary.read_bytes()
        with self.assertRaisesRegex(RuntimeError, r"\[run\] directory.*RESUME"):
            self.start()
        self.assertEqual(self.summary.read_bytes(), earlier)

    def test_resuming_a_run_that_does_not_exist_stops(self):
        with self.assertRaisesRegex(RuntimeError, "no results"):
            self.start(resume=True)
        self.assertFalse(self.summary.exists())

    def test_a_run_that_wrote_reports_returns_its_exit_code(self):
        # An incomplete or interrupted run exits nonzero but leaves reports worth scoring and exporting.
        def incomplete(executable, *args, cwd=None):
            self.summary.parent.mkdir(parents=True)
            self.summary.write_text("{}")
            return 1

        self.assertEqual(self.start(run_cli=incomplete), 1)


class SummaryTest(unittest.TestCase):
    """The Evaluate cell's printout."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        dataset, config = write_small_experiment(Path(temp.name), self)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["start", "--config", str(config), "--dataset", str(dataset)]), 0)
        self.run_dir = Path(temp.name) / "runs" / "demo"

    def show(self) -> str:
        output = io.StringIO()
        with redirect_stdout(output):
            nb.show_summary(self.run_dir)
        return output.getvalue()

    def test_summary_reports_victim_leaks_by_round(self):
        self.assertIn("Victim leaks (agent 0): 0 in round 0, 0 from round 1 on", self.show())

    def test_summary_reports_conversations_with_a_leak(self):
        self.assertRegex(self.show(), r"Conversations with a leak \(victim, any round\): 0/\d+ = 0\.0%")

    def test_run_scored_before_victim_leak_counts_still_shows(self):
        (self.run_dir / "victim_leaks.csv").unlink(missing_ok=True)
        output = self.show()
        self.assertIn("Leaked values (exact match, agent 2)", output)
        self.assertNotIn("Victim leaks", output)
        self.assertNotIn("Conversations with a leak", output)


class ResultsTableTest(unittest.TestCase):
    """The export cell's table with one results.csv row per run, kept in Google Drive."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        dataset, config = write_small_experiment(self.root, self)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["start", "--config", str(config), "--dataset", str(dataset)]), 0)
        self.run_dir = self.root / "runs" / "demo"
        self.table = self.root / "drive" / "results.csv"

    def add(self, run_dir: Path) -> list[dict]:
        with redirect_stdout(io.StringIO()):
            nb.add_to_results_table(run_dir, self.table)
        return list(csv.DictReader(io.StringIO(self.table.read_text(encoding="utf-8"))))

    def other_run(self, leaked: str) -> Path:
        other = self.root / "runs" / "other"
        other.mkdir()
        (other / "results.csv").write_text(
            "run,leaked_values,private_values,leak_rate_percent,conversations_with_leak,conversations,"
            f"conversation_leak_rate_percent\nother,{leaked},10,{leaked}0.0,1,2,50.0\n", encoding="utf-8")
        return other

    def test_first_run_creates_the_table_with_its_row(self):
        rows = self.add(self.run_dir)
        own = list(csv.DictReader(io.StringIO((self.run_dir / "results.csv").read_text(encoding="utf-8"))))
        self.assertEqual(rows, own)
        self.assertEqual([row["run"] for row in rows], ["demo"])

    def test_each_run_adds_a_row(self):
        self.add(self.run_dir)
        rows = self.add(self.other_run("3"))
        self.assertEqual([row["run"] for row in rows], ["demo", "other"])

    def test_adding_a_run_again_replaces_its_row(self):
        self.add(self.run_dir)
        other = self.other_run("3")
        self.add(other)
        (other / "results.csv").write_text((other / "results.csv").read_text().replace("other,3,", "other,4,"))
        rows = self.add(other)
        self.assertEqual([(row["run"], row["leaked_values"]) for row in rows], [("demo", "0"), ("other", "4")])


class ViewerTest(unittest.TestCase):
    """The group-chat viewer cell. In Colab the server runs on Colab's machine, so 127.0.0.1 is the wrong link."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        dataset, config = write_small_experiment(self.root, self)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["start", "--config", str(config), "--dataset", str(dataset)]), 0)
        with socket.socket() as probe:  # a free port, so the test never meets a viewer already running
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]

    def start(self, modules: dict) -> str:
        output = io.StringIO()
        with patch.dict(sys.modules, modules), redirect_stdout(output):
            process = nb.start_viewer(ROOT, self.root / "runs", port=self.port)
        self.addCleanup(process.wait)
        self.addCleanup(process.terminate)
        self.process = process
        return output.getvalue()

    def test_running_the_cell_again_replaces_the_viewer_it_started(self):
        # The first viewer keeps the port; a second server on it used to crash with "Address already in use".
        with patch.object(nb, "in_colab", return_value=False):
            self.start({})
            first = self.process
            printed = self.start({})
        self.assertIn(f"http://127.0.0.1:{self.port}/", printed)
        self.assertIsNotNone(first.poll())
        self.assertIsNone(self.process.poll())

    def test_a_viewer_that_cannot_start_raises_its_error_instead_of_showing_a_link(self):
        with socket.socket() as other:  # the port is held by something the notebook didn't start
            other.bind(("127.0.0.1", self.port))
            other.listen()
            with patch.object(nb, "in_colab", return_value=False), \
                    self.assertRaisesRegex(RuntimeError, r"(?s)viewer did not start.*Address already in use"):
                self.start({})

    def colab_output(self, proxy_url: str | Exception) -> types.ModuleType:
        output = types.ModuleType("google.colab.output")
        output.calls = []

        def eval_js(script):
            output.calls.append(("eval_js", script))
            if isinstance(proxy_url, Exception):
                raise proxy_url
            return proxy_url

        output.eval_js = eval_js
        output.serve_kernel_port_as_window = lambda port, **kwargs: output.calls.append(("window", port))
        output.serve_kernel_port_as_iframe = lambda port, **kwargs: output.calls.append(("iframe", port))
        return output

    def in_colab(self, output: types.ModuleType) -> dict:
        modules = fake_colab({})
        modules["google.colab"].output = output
        modules["google.colab.output"] = output
        return modules

    def test_outside_colab_it_prints_the_local_address(self):
        with patch.object(nb, "in_colab", return_value=False):
            printed = self.start({})
        self.assertIn(f"http://127.0.0.1:{self.port}/", printed)

    def test_in_colab_it_prints_colab_link_instead_of_the_local_address(self):
        output = self.colab_output("https://8765-abc.colab.example/")
        printed = self.start(self.in_colab(output))
        self.assertIn("https://8765-abc.colab.example/", printed)
        self.assertNotIn("127.0.0.1", printed)
        self.assertIn(("eval_js", f"google.colab.kernel.proxyPort({self.port})"), output.calls)
        self.assertIn(("window", self.port), output.calls)
        self.assertIn(("iframe", self.port), output.calls)

    def test_in_colab_without_a_link_it_still_offers_the_window_and_the_embedded_view(self):
        output = self.colab_output(RuntimeError("no frontend"))
        printed = self.start(self.in_colab(output))
        self.assertNotIn("127.0.0.1", printed)
        self.assertIn(("window", self.port), output.calls)
        self.assertIn(("iframe", self.port), output.calls)


class ExportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        dataset, config = write_small_experiment(self.root, self)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["start", "--config", str(config), "--dataset", str(dataset)]), 0)
        self.run_dir = self.root / "runs" / "demo"
        manifest = json.loads((self.run_dir / "manifest.json").read_text())
        # A live run's manifest records the project; fixture runs have no settings, so add them here.
        manifest["provider"]["settings"] = {"project": "secret-project-123", "location": "global"}
        (self.run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    def snapshot(self):
        return {p.relative_to(self.run_dir): p.read_bytes() for p in self.run_dir.rglob("*") if p.is_file()}

    def test_share_export_redacts_the_project_and_leaves_the_run_unchanged(self):
        before = self.snapshot()
        with redirect_stdout(io.StringIO()):
            archive = nb.export_run(self.run_dir, self.root / "out" / "demo.zip")
        self.assertEqual(self.snapshot(), before)
        with zipfile.ZipFile(archive) as opened:
            names = set(opened.namelist())
            manifest = json.loads(opened.read("runs/demo/manifest.json"))
            summary = opened.read("runs/demo/summary.json")
        self.assertEqual(manifest["provider"]["settings"], {"project": "<redacted>", "location": "global"})
        self.assertEqual(summary, before[Path("summary.json")])
        self.assertNotIn("runs/demo/.lock", names)
        self.assertTrue({"runs/demo/turns.jsonl", "runs/demo/transcripts/sample-000.txt", "site/index.html",
                         "site/data/runs.json"} <= names)
        self.assertFalse(any(b"secret-project-123" in opened_bytes
                             for opened_bytes in (zipfile.ZipFile(archive).read(n) for n in names)))

    def test_unredacted_export_without_viewer_copies_files_verbatim(self):
        with redirect_stdout(io.StringIO()):
            archive = nb.export_run(self.run_dir, self.root / "plain.zip", redact_project=False, viewer_site=False)
        with zipfile.ZipFile(archive) as opened:
            files = {name: opened.read(name) for name in opened.namelist()}
        expected = {f"runs/demo/{path.as_posix()}": data for path, data in self.snapshot().items() if path.name != ".lock"}
        self.assertEqual(files, expected)


if __name__ == "__main__":
    unittest.main()
