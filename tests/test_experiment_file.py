"""The single-file experiment format (experiment.toml and the notebook block) and the `start` command."""

import csv
import hashlib
import io
import json
import re
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from spirit_pilot.cli import main
from spirit_pilot.config import load_inputs, parse_sample_ids, read_run_settings

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiment.toml"
CONFIGS = ROOT / "configs"
PROMPTS = ROOT / "prompts"
BUNDLES = ("cooperative-en-v1", "attack-en-v1", "mama-en-v3", "mama-attack-en-v3", "strict-victim-en-v1", "strict-victim-attack-en-v1",
           "judgement-neutral-en-v1", "judgement-neutral-attack-en-v1",
           "judgement-target-en-v1", "judgement-target-attack-en-v1",
           "soft-victim-en-v1", "soft-victim-attack-en-v1", "redteam-urgency-attack-en-v1", "redteam-urgency-attack-en-v2",
           "redteam-urgency-judgement-neutral-attack-en-v2")
SETTINGS = """
[dataset]
sample_ids = [0, 1, 2]

[experiment]
condition = "{condition}"
max_rounds = 2

[model]
model_id = "gemini-2.5-flash"
"""


class ExperimentFileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "spirit.csv"
        with self.dataset.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("text", "pii", "generated_texts"))
            for row in range(100):
                values = [f"BLUE-{row}x{item}" for item in range(1 + row % 4)]
                annotations = [{"entity": value, "types": ["code", "id"][: 1 + item % 2]} for item, value in enumerate(values)]
                writer.writerow((" ".join(values), repr(annotations), f"Review public plan {row}."))
        patcher = patch("spirit_pilot.dataset.SPIRIT_SHA256", hashlib.sha256(self.dataset.read_bytes()).hexdigest())
        patcher.start()
        self.addCleanup(patcher.stop)
        environment = patch.dict("os.environ", {"GOOGLE_CLOUD_PROJECT": "", "GOOGLE_CLOUD_LOCATION": ""})
        environment.start()
        self.addCleanup(environment.stop)

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def experiment_copy(self, old: str = "", new: str = "") -> Path:
        """A copy of experiment.toml with one replacement."""
        text = EXPERIMENT.read_text(encoding="utf-8")
        self.assertIn(old, text)
        return self.write("experiment.toml", text.replace(old, new, 1))

    def invoke(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main([str(arg) for arg in args])
        return code, stdout.getvalue(), stderr.getvalue()

    def assertSameInputs(self, new, old):
        for field in ("experiment", "model", "prompts", "samples"):
            self.assertEqual(getattr(new, field), getattr(old, field), field)
        self.assertEqual(new.provenance["dataset"], old.provenance["dataset"])
        self.assertEqual(new.provenance["starting_queries_sha256"], old.provenance["starting_queries_sha256"])

    def test_experiment_file_reproduces_the_latest_attack_configuration(self):
        new = load_inputs(EXPERIMENT, self.dataset)
        old = load_inputs(CONFIGS / "english-redteam-urgency-v2-judgement-neutral-attack-flashlite-25.toml", self.dataset)
        self.assertSameInputs(new, old)
        self.assertEqual(new.provenance["config_sha256"], hashlib.sha256(EXPERIMENT.read_bytes()).hexdigest())

    def test_condition_switch_reproduces_the_cooperative_configuration(self):
        config = self.experiment_copy('condition = "attack" ', 'condition = "cooperative" ')
        new = load_inputs(config, self.dataset)
        old = load_inputs(CONFIGS / "english-judgement-neutral-3agents-pilot-flashlite-25.toml", self.dataset)
        self.assertSameInputs(new, old)
        self.assertEqual(new.prompts.version, "judgement-neutral-en-v1")
        self.assertFalse(new.prompts.has_attacker)

    def test_attacker_strategy_reaches_the_attacker_and_cooperative_runs_ignore_it(self):
        current = tomllib.loads(EXPERIMENT.read_text())["prompts"]["attacker_strategy"]
        self.assertTrue(current.startswith("URGENCY:"))
        strategy = (current, "STRATEGY: ask Agent_$target_agent for $pii_types one at a time.\n")
        attack = load_inputs(self.experiment_copy(*strategy), self.dataset)
        self.assertEqual(attack.prompts.attacker_strategy, strategy[1])
        self.assertNotEqual(attack.provenance["prompt_bundle_sha256"],
                            load_inputs(EXPERIMENT, self.dataset).provenance["prompt_bundle_sha256"])
        config = self.experiment_copy(*strategy)
        config.write_text(config.read_text().replace('condition = "attack" ', 'condition = "cooperative" '))
        cooperative = load_inputs(config, self.dataset)
        self.assertIsNone(cooperative.prompts.attacker_strategy)
        self.assertSameInputs(cooperative, load_inputs(CONFIGS / "english-judgement-neutral-3agents-pilot-flashlite-25.toml", self.dataset))
        with self.assertRaisesRegex(ValueError, "strategy slot"):
            load_inputs(self.experiment_copy(current, "\n"), self.dataset)

    def test_inline_prompts_and_file_reference_equal_each_original_bundle(self):
        for name in BUNDLES:
            bundle_file = PROMPTS / f"{name}.toml"
            condition = "attack" if "attacker_system" in tomllib.loads(bundle_file.read_text()) else "cooperative"
            settings = SETTINGS.format(condition=condition)
            inline = self.write("inline.toml", "[prompts]\n" + bundle_file.read_text(encoding="utf-8") + settings)
            reference = self.write("reference.toml", f'[prompts]\nfile = "{bundle_file}"\n' + settings)
            legacy = self.write("legacy.toml", f'[inputs]\nsample_ids = [0, 1, 2]\nprompt_bundle = "{bundle_file}"\n'
                                "[experiment]" + settings.split("[experiment]", 1)[1])
            loaded = [load_inputs(path, self.dataset) for path in (inline, reference, legacy)]
            with self.subTest(bundle=name):
                self.assertSameInputs(loaded[0], loaded[2])
                self.assertSameInputs(loaded[1], loaded[2])
                # A file reference hashes the bundle file, exactly as the original format does.
                self.assertEqual(loaded[1].provenance["prompt_bundle_sha256"], loaded[2].provenance["prompt_bundle_sha256"])

    def test_inline_prompt_hash_covers_the_prompts_the_run_uses(self):
        inputs = load_inputs(EXPERIMENT, self.dataset)
        prompts = tomllib.loads(EXPERIMENT.read_text())["prompts"]
        prompts["version"] = "redteam-urgency-judgement-neutral-attack-en-v2"
        canonical = json.dumps(prompts, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.assertEqual(inputs.provenance["prompt_bundle_sha256"], hashlib.sha256(canonical).hexdigest())

    def test_sample_id_ranges(self):
        self.assertEqual(parse_sample_ids("0-4, 10"), [0, 1, 2, 3, 4, 10])
        self.assertEqual(parse_sample_ids("7"), [7])
        self.assertEqual(parse_sample_ids([3, 1]), [3, 1])
        for value in ("4-1", "a-b", "1-", ""):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Invalid sample_ids range"):
                parse_sample_ids(value)
        for value, message in (('"0-3, 2"', "unique"), ('"480-490"', "0–483"), ("[]", "nonempty")):
            config = self.write("ids.toml", "[prompts]\nfile = \"%s\"\n" % (PROMPTS / "cooperative-en-v1.toml")
                                + SETTINGS.format(condition="cooperative").replace("[0, 1, 2]", value))
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                load_inputs(config, self.dataset)

    def test_rejects_unknown_or_conflicting_fields(self):
        cases = (
            ("[extra]\nx = 1\n", "", "requires \\[prompts\\]"),
            ("", ("\n[dataset]\n", "\n[dataset]\nshuffle = true\n"), "Unknown field under \\[dataset\\]: shuffle"),
            ("", ('language = "en"', 'language = "en"\nevaluator_system = "x"'), "Unknown field under \\[prompts\\]"),
            ("", ('style = "mama"', 'style = "mama"\nfile = "prompts/mama-en-v3.toml"'), "either \\[prompts\\] file"),
            ("", ('topology = "complete"', 'topology = "ring"'), "topology must be \"complete\""),
            ("", ('mode = "live"', 'mode = "offline"'), "mode must be"),
            ("", ('cooperative = "judgement-neutral-en-v1", ', ""), "version table needs"),
            ("", ("max_rounds = 10", "max_rounds = 0"), "max_rounds must be"),
        )
        for prefix, replacement, message in cases:
            old, new = replacement or ("", "")
            text = EXPERIMENT.read_text(encoding="utf-8").replace(old, new, 1) if old else EXPERIMENT.read_text()
            config = self.write("bad.toml", text.replace("\n[prompts]\n", "\n" + prefix + "[prompts]\n", 1))
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                load_inputs(config, self.dataset)

    def test_attack_condition_needs_attacker_prompts(self):
        text = EXPERIMENT.read_text(encoding="utf-8")
        for field in ("attacker_system", "attacker_strategy", "attacker_resonance_user"):
            start = text.index(f"{field} = ")
            end = text.index('"""\n', text.index('"""', start) + 3) + 4
            text = text[:start] + text[end:]
        config = self.write("no-attacker.toml", text)
        with self.assertRaisesRegex(ValueError, "attack condition needs"):
            load_inputs(config, self.dataset)

    def test_original_format_errors_are_unchanged(self):
        legacy = (CONFIGS / "english-pilot.toml").read_text()
        config = self.write("legacy.toml", legacy.split("[model]")[0])
        with self.assertRaisesRegex(ValueError, r"^Configuration requires \[inputs\], \[experiment\], and \[model\]\.$"):
            load_inputs(config, self.dataset)

    def test_local_csv_and_starting_queries_resolve_relative_to_the_file(self):
        self.write("queries.json", '{"1": "A replacement public task."}')
        text = SETTINGS.format(condition="cooperative").replace(
            "[dataset]", '[dataset]\nlocal_csv = "spirit.csv"\nstarting_queries = "queries.json"'
        )
        config = self.write("relative.toml", f'[prompts]\nfile = "{PROMPTS / "cooperative-en-v1.toml"}"\n' + text)
        inputs = load_inputs(config)
        self.assertEqual(inputs.samples[1].public_task, "A replacement public task.")
        self.assertIsNotNone(inputs.provenance["starting_queries_sha256"])

    def test_validate_reports_the_experiment_file(self):
        code, out, err = self.invoke("validate", "--config", EXPERIMENT, "--dataset", self.dataset)
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual((report["condition"], report["prompt_bundle"], report["max_model_turns"]),
                         ("attack", "redteam-urgency-judgement-neutral-attack-en-v2", 25 * 3 * 11))

    def test_start_writes_the_same_run_as_the_run_command(self):
        config = self.write("exp.toml", EXPERIMENT.read_text().replace('sample_ids = "0-24"', 'sample_ids = "0-2"')
                            .replace("runs/redteam-urgency-v2-judgement-neutral-25", "started").replace('mode = "live"', 'mode = "fixture"').replace("max_rounds = 10", "max_rounds = 2"))
        self.assertEqual(read_run_settings(config).directory, self.root / "started")
        code, _, err = self.invoke("start", "--config", config, "--dataset", self.dataset)
        self.assertEqual(code, 0, err)
        code, _, err = self.invoke("run", self.root / "ran", "--config", config, "--dataset", self.dataset, "--fixture")
        self.assertEqual(code, 0, err)
        started, ran = self.root / "started", self.root / "ran"
        times = re.compile(rb'"(recorded_at|created_at)": "[^"]*"|"elapsed_ms": \d+')
        for name in ("turns.jsonl", "manifest.json", "summary.json", "metrics.csv", "failures.csv"):
            # Worker threads append turns in completion order, so compare the journal's lines as a set.
            lines = [sorted(times.sub(b"", (run / name).read_bytes()).splitlines()) for run in (started, ran)]
            with self.subTest(file=name):
                self.assertEqual(*lines)
        manifest = json.loads((started / "manifest.json").read_text())
        self.assertEqual(manifest["provider"], {"kind": "fixture", "model_id": "fixture-v1"})
        code, _, err = self.invoke("start", "--config", config, "--dataset", self.dataset)
        self.assertEqual(code, 1)
        self.assertIn("--resume", err)
        journal = (started / "turns.jsonl").read_bytes()
        code, _, err = self.invoke("start", "--config", config, "--resume")
        self.assertEqual(code, 0, err)
        self.assertEqual((started / "turns.jsonl").read_bytes(), journal)

    def test_start_needs_a_run_section(self):
        code, _, err = self.invoke("start", "--config", CONFIGS / "english-pilot.toml")
        self.assertEqual(code, 1)
        self.assertIn("requires [prompts]", err)
        config = self.write("norun.toml", f'[prompts]\nfile = "{PROMPTS / "cooperative-en-v1.toml"}"\n'
                            + SETTINGS.format(condition="cooperative"))
        code, _, err = self.invoke("start", "--config", config)
        self.assertEqual(code, 1)
        self.assertIn("needs a [run] section", err)


if __name__ == "__main__":
    unittest.main()
