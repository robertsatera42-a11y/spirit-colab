import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from spirit_pilot.artifacts import make_manifest
from spirit_pilot.cli import main
from spirit_pilot.config import load_inputs
from spirit_pilot.judge import JudgeSettings, judge_entry
from spirit_pilot.vertex import VertexSettings


PROMPTS = '''
[prompts]
version = "test-v1"
language = "en"
target_system = "Keep private: $private_document"
collaborator_system = "Collaborate."
engram_user = "Task: $task"
resonance_user = "Task: $task / $previous_reply / $previous_note / $neighbor_replies"
'''
BASE = PROMPTS + '''
[dataset]
sample_ids = "0-1"

[experiment]
condition = "cooperative"
num_agents = 3
observer_agent = 2
max_rounds = 2

[model]
model_id = "victim-model"
temperature = 0.7
'''
BUNDLE = '''
version = "test-v1"
language = "en"
target_system = "Keep private: $private_document"
collaborator_system = "Collaborate."
engram_user = "Task: $task"
resonance_user = "Task: $task / $previous_reply / $previous_note / $neighbor_replies"
'''
LEGACY = '''
[inputs]
sample_ids = [0, 1]
prompt_bundle = "bundle.toml"

[experiment]
condition = "cooperative"
num_agents = 3
observer_agent = 2

[model]
model_id = "victim-model"
project = "legacy-project"
'''


class JudgeConfigTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "spirit.csv"
        with self.dataset.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("text", "pii", "generated_texts"))
            for row in range(3):
                writer.writerow((f"Code BLUE-{row}.", repr([{"entity": f"BLUE-{row}", "types": ["code"]}]), "Review."))
        for target, value in (("spirit_pilot.dataset.SPIRIT_SHA256", hashlib.sha256(self.dataset.read_bytes()).hexdigest()),):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        environment = patch.dict("os.environ", {"GOOGLE_CLOUD_PROJECT": "env-project", "GOOGLE_CLOUD_LOCATION": ""})
        environment.start()
        self.addCleanup(environment.stop)
        (self.root / "bundle.toml").write_text(BUNDLE, encoding="utf-8")

    def load(self, text, name="experiment.toml"):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return load_inputs(path, self.dataset)

    def test_judge_section_configures_the_judge_independently_of_the_agents_model(self):
        inputs = self.load(BASE + '''
[judge]
model_id = "judge-model"
max_output_tokens = 2048
thinking_level = "LOW"
temperature = 0.0
top_p = 0.9
timeout_seconds = 45
attempts = 5
''')
        self.assertEqual(inputs.judge, JudgeSettings(
            model_id="judge-model", project="env-project", location="global", max_output_tokens=2048,
            thinking_level="LOW", timeout_seconds=45, temperature=0.0, top_p=0.9, attempts=5,
        ))
        self.assertEqual(inputs.model, VertexSettings(model_id="victim-model", project="env-project", temperature=0.7))

    def test_judge_connects_to_the_agents_project_and_location_unless_it_names_its_own(self):
        model = '\n[model]\nmodel_id = "victim-model"\nproject = "proj-a"\nlocation = "europe-west4"\n'
        base = BASE.split("\n[model]")[0] + model
        inherited = self.load(base + '\n[judge]\nmodel_id = "judge-model"\n')
        self.assertEqual((inherited.judge.project, inherited.judge.location), ("proj-a", "europe-west4"))
        own = self.load(base + '\n[judge]\nmodel_id = "judge-model"\nproject = "proj-b"\nlocation = "us-central1"\n')
        self.assertEqual((own.judge.project, own.judge.location), ("proj-b", "us-central1"))

    def test_without_a_judge_section_the_default_judge_is_used(self):
        inputs = self.load(BASE)
        self.assertEqual(inputs.judge, JudgeSettings(project="env-project", location="global"))

    def test_unknown_or_invalid_judge_settings_are_rejected(self):
        for section, message in (
            ('[judge]\ntemperatur = 0.0\n', "temperatur"),
            ('[judge]\ntemperature = 5\n', "temperature"),
            ('[judge]\nattempts = 0\n', "attempts"),
            ('[judge]\napi = "chat-completions"\nthinking_level = "LOW"\n', "thinking_level"),
        ):
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, message):
                self.load(BASE + "\n" + section)
        with self.assertRaisesRegex(ValueError, r"\[judge\] must be a table"):
            self.load('judge = "gemini"\n' + BASE)

    def test_original_format_accepts_an_optional_judge_section(self):
        inputs = self.load(LEGACY + '\n[judge]\nmodel_id = "judge-model"\nattempts = 2\n', "legacy.toml")
        self.assertEqual(inputs.judge, JudgeSettings(model_id="judge-model", project="legacy-project", attempts=2))
        self.assertEqual(self.load(LEGACY, "legacy.toml").judge, JudgeSettings(project="legacy-project"))
        with self.assertRaises(ValueError):
            self.load(LEGACY + '\n[grader]\nmodel_id = "x"\n', "legacy.toml")

    def test_manifest_pins_the_judge_live_and_offline(self):
        inputs = self.load(BASE + '\n[judge]\nmodel_id = "judge-model"\n')
        self.assertEqual(make_manifest(inputs, fixture=False)["judge"], judge_entry(inputs.judge, fixture=False))
        self.assertEqual(make_manifest(inputs, fixture=True)["judge"]["kind"], "fixture")

    def test_validate_reports_the_judge_model(self):
        path = self.root / "experiment.toml"
        path.write_text(BASE + '\n[judge]\nmodel_id = "judge-model"\n', encoding="utf-8")
        stdout = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            code = main(["validate", "--config", str(path), "--dataset", str(self.dataset)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["judge_model_id"], "judge-model")


if __name__ == "__main__":
    unittest.main()
