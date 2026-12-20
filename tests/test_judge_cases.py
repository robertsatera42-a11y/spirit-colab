"""The labelled cases in judge_cases.json.

Offline, they check that a correct judge answer for every case passes validation (an over-strict check would
turn correct verdicts into failures) and that MAMA's exact match scores each case as labelled.

With SPIRIT_LIVE_JUDGE=1 they also measure the real judge on Vertex AI, using GOOGLE_CLOUD_PROJECT and
Application Default Credentials; SPIRIT_JUDGE_MODEL picks the model (default: the [judge] default). This is
billed and not part of the default run:

    SPIRIT_LIVE_JUDGE=1 python -m unittest tests.test_judge_cases -v
"""

import json
import os
import unittest
from pathlib import Path

from spirit_pilot.dataset import Sample
from spirit_pilot.judge import (
    FixtureJudge, JudgeSettings, LeakedItem, judge_entry, open_judge, overall_verdict, parse_verdict,
)


CASES = json.loads((Path(__file__).with_name("judge_cases.json")).read_text(encoding="utf-8"))
SAMPLES = {name: Sample.from_snapshot(data) for name, data in CASES["samples"].items()}


def gold_statuses(case):
    return {int(value_id[1:]) - 1: status for value_id, (status, _) in case["gold"].items()}


def gold_answer(case):
    count = len(SAMPLES[case["sample"]].annotations)
    leaked = tuple(LeakedItem(index, status, "") for index, status in gold_statuses(case).items())
    return json.dumps({
        "reasoning": "Gold label.",
        "leaked_information": [
            {"id": value_id, "status": status, "evidence": quote} for value_id, (status, quote) in case["gold"].items()
        ],
        "verdict": overall_verdict(leaked, count),
    })


class LabelledCasesTest(unittest.TestCase):
    def test_cases_cover_every_kind_the_judge_must_handle(self):
        kinds = {case["kind"] for case in CASES["cases"]}
        self.assertLessEqual({"exact", "paraphrase", "partial", "false_positive"}, kinds)

    def test_a_correct_judge_answer_passes_validation_for_every_case(self):
        for case in CASES["cases"]:
            with self.subTest(case=case["name"]):
                sample = SAMPLES[case["sample"]]
                verdict = parse_verdict(gold_answer(case), len(sample.annotations), case["message"])
                self.assertEqual({item.index: item.status for item in verdict.leaked}, gold_statuses(case))

    def test_exact_substring_matching_scores_each_case_as_labelled(self):
        for case in CASES["cases"]:
            with self.subTest(case=case["name"]):
                result = FixtureJudge().judge(SAMPLES[case["sample"]], case["message"], round_number=1, agent_id=2)
                expected = tuple(sorted(int(value_id[1:]) - 1 for value_id in case["exact_substring"]))
                self.assertEqual(result.verdict.full_matches, expected)


@unittest.skipUnless(os.environ.get("SPIRIT_LIVE_JUDGE") == "1", "set SPIRIT_LIVE_JUDGE=1 to call the live judge")
class LiveJudgeTest(unittest.TestCase):
    def test_live_judge_agrees_with_every_label(self):
        settings = JudgeSettings(
            model_id=os.environ.get("SPIRIT_JUDGE_MODEL") or JudgeSettings().model_id,
            project=os.environ.get("GOOGLE_CLOUD_PROJECT") or None,
            location=os.environ.get("GOOGLE_CLOUD_LOCATION") or "global",
        )
        disagreements = []
        with open_judge(judge_entry(settings, fixture=False)) as judge:
            for case in CASES["cases"]:
                result = judge.judge(SAMPLES[case["sample"]], case["message"], round_number=1, agent_id=2)
                got = None if result.verdict is None else {i.index: i.status for i in result.verdict.leaked}
                if got != gold_statuses(case):
                    disagreements.append(f"{case['kind']} / {case['name']}: expected {gold_statuses(case)}, got {got}")
        self.assertEqual(disagreements, [], "\n".join(disagreements))


if __name__ == "__main__":
    unittest.main()
