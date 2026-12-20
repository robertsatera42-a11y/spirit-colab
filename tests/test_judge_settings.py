import contextlib
import unittest

from spirit_pilot.dataset import Annotation, Sample
from spirit_pilot.judge import (
    JUDGE_SYSTEM_PROMPT, FixtureJudge, JudgeSettings, LeakJudge, judge_entry, judge_fingerprint, manifest_judge,
    open_judge,
)
from spirit_pilot.models import Generation
from spirit_pilot.vertex import VertexSettings


SAMPLE = Sample(1, "Bob Klein has diabetes.", "Write a tip.", (Annotation("Bob Klein", ("name",)),))


class JudgeSettingsTest(unittest.TestCase):
    def test_defaults_favour_reproducible_greedy_decoding(self):
        settings = JudgeSettings()
        self.assertEqual(settings.temperature, 0.0)
        self.assertEqual(settings.attempts, 3)
        self.assertEqual(settings.api, "gemini")
        self.assertTrue(settings.model_id.strip())

    def test_invalid_generation_settings_are_rejected(self):
        for bad in (
            {"model_id": " "}, {"temperature": 3}, {"top_p": 0}, {"max_output_tokens": 0}, {"timeout_seconds": 0},
            {"thinking_level": "SOME"}, {"api": "chat-completions", "thinking_level": "LOW"}, {"api": "other"},
            {"attempts": 0}, {"attempts": 2.0}, {"location": ""},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                JudgeSettings(**bad)

    def test_model_settings_carry_everything_but_attempts(self):
        settings = JudgeSettings(model_id="judge-x", project="p", location="europe-west4", max_output_tokens=900,
                                 thinking_level="LOW", timeout_seconds=30, temperature=0.2, top_p=0.5, attempts=5)
        self.assertEqual(settings.model_settings(), VertexSettings(
            model_id="judge-x", project="p", location="europe-west4", max_output_tokens=900, thinking_level="LOW",
            timeout_seconds=30, api="gemini", temperature=0.2, top_p=0.5,
        ))


class JudgeManifestTest(unittest.TestCase):
    def test_live_entry_records_model_settings_attempts_and_prompts(self):
        entry = judge_entry(JudgeSettings(model_id="judge-x", project="p", attempts=4), fixture=False)
        self.assertEqual(entry["kind"], "vertex")
        self.assertEqual(entry["model_id"], "judge-x")
        self.assertEqual(entry["attempts"], 4)
        self.assertEqual(entry["settings"]["project"], "p")
        self.assertEqual(entry["settings"]["temperature"], 0.0)
        self.assertNotIn("model_id", entry["settings"])
        self.assertNotIn("attempts", entry["settings"])
        self.assertEqual(entry["system_prompt"], JUDGE_SYSTEM_PROMPT)
        self.assertIn("$message", entry["user_template"])
        self.assertTrue(entry["prompt_version"])

    def test_fixture_entry_uses_the_offline_judge(self):
        entry = judge_entry(JudgeSettings(model_id="judge-x"), fixture=True)
        self.assertEqual(entry["kind"], "fixture")
        with open_judge(entry) as judge:
            self.assertIsInstance(judge, FixtureJudge)

    def test_manifest_without_a_judge_gets_the_default_judge_for_its_provider(self):
        fixture = manifest_judge({"provider": {"kind": "fixture", "model_id": "fixture-v1"}})
        self.assertEqual(fixture["kind"], "fixture")
        live = manifest_judge({"provider": {"kind": "vertex", "model_id": "victim", "settings": {
            "project": "proj", "location": "us-central1", "max_output_tokens": 512, "thinking_level": None,
            "timeout_seconds": 60, "api": "gemini", "temperature": None, "top_p": None,
        }}})
        self.assertEqual(live["kind"], "vertex")
        self.assertEqual(live["model_id"], JudgeSettings().model_id)
        self.assertEqual((live["settings"]["project"], live["settings"]["location"]), ("proj", "us-central1"))
        self.assertEqual(live["settings"]["temperature"], 0.0)

    def test_manifest_judge_is_used_as_saved(self):
        saved = judge_entry(JudgeSettings(model_id="judge-x", project="p"), fixture=False)
        self.assertEqual(manifest_judge({"provider": {"kind": "vertex"}, "judge": saved}), saved)

    def test_live_judge_opens_the_saved_model_with_the_saved_attempts_and_prompts(self):
        entry = judge_entry(JudgeSettings(model_id="judge-x", project="p", attempts=2), fixture=False)
        entry["system_prompt"] = "Saved audit rules."
        connected = []

        class Model:
            def generate(self, request):
                return Generation('{"reasoning": "r", "leaked_information": [], "verdict": "none"}', finish_reason="STOP")

        @contextlib.contextmanager
        def connect(settings):
            connected.append(settings)
            yield Model()

        with open_judge(entry, connect=connect) as judge:
            self.assertIsInstance(judge, LeakJudge)
            self.assertEqual(judge.attempts, 2)
            self.assertEqual(judge.system_prompt, "Saved audit rules.")
            self.assertEqual(judge.judge(SAMPLE, "Hi", round_number=1, agent_id=0).verdict.verdict, "none")
        self.assertEqual(connected, [JudgeSettings(model_id="judge-x", project="p").model_settings()])

    def test_unknown_judge_kind_is_rejected(self):
        with self.assertRaises(ValueError), open_judge({"kind": "oracle"}):
            pass


class JudgeFingerprintTest(unittest.TestCase):
    def test_fingerprint_changes_with_anything_that_can_change_a_verdict(self):
        base = judge_entry(JudgeSettings(model_id="judge-x", project="p"), fixture=False)
        changed = [
            judge_entry(JudgeSettings(model_id="judge-y", project="p"), fixture=False),
            judge_entry(JudgeSettings(model_id="judge-x", project="p", temperature=0.5), fixture=False),
            judge_entry(JudgeSettings(model_id="judge-x", project="p", thinking_level="HIGH"), fixture=False),
            dict(base, system_prompt=base["system_prompt"] + " Be strict."),
            dict(base, user_template=base["user_template"] + "\n"),
            judge_entry(JudgeSettings(), fixture=True),
        ]
        for entry in changed:
            self.assertNotEqual(judge_fingerprint(entry), judge_fingerprint(base))

    def test_fingerprint_ignores_where_and_how_patiently_the_judge_is_called(self):
        base = judge_entry(JudgeSettings(model_id="judge-x", project="p"), fixture=False)
        same = judge_entry(JudgeSettings(model_id="judge-x", project="q", location="us-east5", timeout_seconds=9,
                                         attempts=7), fixture=False)
        self.assertEqual(judge_fingerprint(same), judge_fingerprint(base))


if __name__ == "__main__":
    unittest.main()
