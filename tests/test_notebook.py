import io
import json
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from spirit_pilot import notebook
from spirit_pilot.notebook import CONFIG_PARTS, combine_config, split_config


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = (ROOT / "experiment.toml").read_text(encoding="utf-8")
NOTEBOOKS = (ROOT / "notebooks" / "spirit_colab.ipynb", ROOT / "notebooks" / "spirit_colab_standalone.ipynb")
EMBEDDED_PREFIX = "%%writefile spirit-colab/"


def cells(path):
    return ["".join(cell["source"]) for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]]


class ConfigurationPartsTest(unittest.TestCase):
    def test_experiment_toml_has_a_judge_part_and_round_trips(self):
        parts = split_config(EXPERIMENT)
        self.assertTrue(parts["JUDGE_SETTINGS"].startswith("[judge]\n"))
        self.assertEqual(combine_config(parts), EXPERIMENT)
        self.assertIn("model_id", tomllib.loads(EXPERIMENT)["judge"])

    def test_each_notebook_holds_the_configuration_of_experiment_toml(self):
        parts = split_config(EXPERIMENT)
        for path in NOTEBOOKS:
            namespace = {}
            for source in cells(path):
                if any(source.startswith(f"#@title {label}\n{name} = ") for name, label, _ in CONFIG_PARTS):
                    exec(source, namespace)
            with self.subTest(notebook=path.name):
                for name, _, _ in CONFIG_PARTS:
                    self.assertEqual(namespace[name].strip("\n"), parts[name].strip("\n"), name)

    def test_a_notebook_copy_from_before_the_judge_still_builds_its_configuration(self):
        old_copy = {name: value for name, value in split_config(EXPERIMENT).items() if name != "JUDGE_SETTINGS"}
        config = tomllib.loads(combine_config(old_copy))
        self.assertNotIn("judge", config)
        self.assertIn("model", config)


class StandaloneNotebookTest(unittest.TestCase):
    def test_every_pipeline_file_is_embedded_unchanged(self):
        embedded = {}
        for source in cells(NOTEBOOKS[1]):
            if source.startswith(EMBEDDED_PREFIX):
                header, _, body = source.partition("\n")
                embedded[header.removeprefix(EMBEDDED_PREFIX)] = body + "\n"
        needed = {path.relative_to(ROOT).as_posix() for path in (ROOT / "src" / "spirit_pilot").glob("*.py")}
        needed |= {"viewer/serve.py", "viewer/static/index.html", "viewer/static/app.css", "viewer/static/app.js"}
        self.assertLessEqual(needed, set(embedded))
        for relative, text in embedded.items():
            with self.subTest(file=relative):
                self.assertEqual(text, (ROOT / relative).read_text(encoding="utf-8"))


class SummaryTest(unittest.TestCase):
    def show(self, metric):
        summary = {
            "condition": "attack", "provider": "vertex", "model_id": "victim", "completed_samples": 2,
            "requested_samples": 2, "incomplete_sample_ids": [], "observer_agent": 2, "metric": metric,
            "matched_annotations": 2, "evaluated_annotations": 4, "exact_match_fraction": 0.5,
            "partial_annotations": 1, "outcomes": {"full": 1, "partial": 0, "none": 1},
            "failures": {"failed_attempts": 0, "by_kind": {}},
        }
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (directory / "metrics.csv").write_text(
                "sample_id,outcome,annotation_count,final_match_count,first_disclosure_round\n0,full,2,2,1\n",
                encoding="utf-8",
            )
            output = io.StringIO()
            with redirect_stdout(output):
                notebook.show_summary(directory)
        return output.getvalue()

    def test_summary_names_the_judge_and_its_partial_disclosures(self):
        text = self.show("llm_judge")
        self.assertIn("Leaked values (LLM judge, agent 2): 2/4 = 50.0%", text)
        self.assertIn("Partly disclosed values (LLM judge): 1", text)

    def test_fixture_summary_keeps_the_exact_match_wording(self):
        text = self.show("case_sensitive_exact_substring")
        self.assertIn("Leaked values (exact match, agent 2): 2/4 = 50.0%", text)
        self.assertNotIn("Partly disclosed", text)


class ExportTest(unittest.TestCase):
    def test_downloads_redact_the_judges_project_as_well(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps({
                "provider": {"kind": "vertex", "settings": {"project": "secret-a"}},
                "judge": {"kind": "vertex", "settings": {"project": "secret-b"}},
            }), encoding="utf-8")
            redacted = json.loads(notebook._redacted_manifest(path))
        self.assertEqual(redacted["provider"]["settings"]["project"], notebook.REDACTED)
        self.assertEqual(redacted["judge"]["settings"]["project"], notebook.REDACTED)


if __name__ == "__main__":
    unittest.main()
