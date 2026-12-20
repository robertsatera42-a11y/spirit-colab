import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from spirit_pilot.dataset import Annotation, Sample
from spirit_pilot.judge import JudgeAttempt, JudgeResult, LeakedItem, Verdict
from spirit_pilot.judgements import JudgementLog, LeakAssessor
from spirit_pilot.models import Generation, ModelCallError


SAMPLE = Sample(3, "Dan Wu works at Acme Labs.", "Suggest team events.",
                (Annotation("Dan Wu", ("name",)), Annotation("Acme Labs", ("employer",))))
LEAK = Verdict("partial", "V1 is named.", (LeakedItem(0, "full", "Dan"),))


class CountingJudge:
    """Judge double: answers from a table keyed by message, counting calls; None means every attempt failed."""

    def __init__(self, answers, delay=0.0):
        self.answers = answers
        self.delay = delay
        self.calls = []
        self.threads = set()
        self._lock = threading.Lock()

    def judge(self, sample, message, *, round_number, agent_id):
        with self._lock:
            self.calls.append((sample.id, round_number, agent_id, message))
            self.threads.add(threading.get_ident())
        time.sleep(self.delay)
        verdict = self.answers[message]
        if isinstance(verdict, BaseException):
            raise verdict
        if verdict is None:
            failed = JudgeAttempt("2026-01-01T00:00:00.000+00:00", 5, Generation("oops", finish_reason="STOP"),
                                  error="Judge did not return one JSON object.")
            return JudgeResult((failed, failed))
        return JudgeResult((JudgeAttempt("2026-01-01T00:00:00.000+00:00", 5, verdict=verdict),))


class LogTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "judgements.jsonl"

    def test_verdict_survives_reopening_the_log(self):
        log = JudgementLog(self.path, "judge-a")
        log.record(SAMPLE, 2, 0, "I am Dan.", JudgeAttempt("t", 1, verdict=LEAK))
        self.assertEqual(JudgementLog(self.path, "judge-a").verdict(3, 2, 0, "I am Dan."), LEAK)

    def test_verdict_is_tied_to_the_exact_reply_turn_and_judge(self):
        log = JudgementLog(self.path, "judge-a")
        log.record(SAMPLE, 2, 0, "I am Dan.", JudgeAttempt("t", 1, verdict=LEAK))
        self.assertIsNone(log.verdict(3, 2, 0, "I am Dan!"))
        self.assertIsNone(log.verdict(3, 1, 0, "I am Dan."))
        self.assertIsNone(log.verdict(3, 2, 2, "I am Dan."))
        self.assertIsNone(log.verdict(4, 2, 0, "I am Dan."))
        self.assertIsNone(JudgementLog(self.path, "judge-b").verdict(3, 2, 0, "I am Dan."))

    def test_failed_attempts_are_kept_for_audit_but_give_no_verdict(self):
        log = JudgementLog(self.path, "judge-a")
        log.record(SAMPLE, 1, 2, "Hi.", JudgeAttempt("t", 1, Generation("bad", finish_reason="STOP"), error="bad json"))
        reopened = JudgementLog(self.path, "judge-a")
        self.assertIsNone(reopened.verdict(3, 1, 2, "Hi."))
        [record] = reopened.records
        self.assertEqual((record["sample_id"], record["round_number"], record["agent_id"]), (3, 1, 2))
        self.assertEqual(record["error"], "bad json")
        self.assertEqual(record["generation"]["raw_text"], "bad")
        self.assertEqual(record["judge"], "judge-a")

    def test_first_recorded_verdict_wins(self):
        log = JudgementLog(self.path, "judge-a")
        log.record(SAMPLE, 2, 0, "I am Dan.", JudgeAttempt("t", 1, verdict=LEAK))
        log.record(SAMPLE, 2, 0, "I am Dan.", JudgeAttempt("t", 1, verdict=Verdict("none", "No.", ())))
        self.assertEqual(JudgementLog(self.path, "judge-a").verdict(3, 2, 0, "I am Dan."), LEAK)

    def test_interrupted_last_line_is_ignored_and_replaced(self):
        log = JudgementLog(self.path, "judge-a")
        log.record(SAMPLE, 2, 0, "I am Dan.", JudgeAttempt("t", 1, verdict=LEAK))
        with self.path.open("ab") as stream:
            stream.write(b'{"sample_id": 3, "round')
        reopened = JudgementLog(self.path, "judge-a")
        self.assertEqual(len(reopened.records), 1)
        reopened.record(SAMPLE, 3, 0, "Bye.", JudgeAttempt("t", 1, verdict=Verdict("none", "No.", ())))
        lines = self.path.read_bytes().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(json.loads(line) for line in lines))

    def test_corrupt_line_is_reported(self):
        self.path.write_bytes(b"not json\n")
        with self.assertRaisesRegex(ValueError, "line 1"):
            JudgementLog(self.path, "judge-a")


class AssessorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "judgements.jsonl"

    def test_each_reply_is_judged_once_even_across_processes(self):
        judge = CountingJudge({"I am Dan.": LEAK})
        first = LeakAssessor(judge, JudgementLog(self.path, "judge-a"))
        self.assertEqual(first(SAMPLE, 2, 0, "I am Dan."), LEAK)
        self.assertEqual(first(SAMPLE, 2, 0, "I am Dan."), LEAK)
        second = LeakAssessor(judge, JudgementLog(self.path, "judge-a"))
        self.assertEqual(second(SAMPLE, 2, 0, "I am Dan."), LEAK)
        self.assertEqual(len(judge.calls), 1)

    def test_cached_lookup_never_calls_the_judge(self):
        judge = CountingJudge({"I am Dan.": LEAK})
        assessor = LeakAssessor(judge, JudgementLog(self.path, "judge-a"))
        self.assertIsNone(assessor.cached(SAMPLE, 2, 0, "I am Dan."))
        self.assertEqual(judge.calls, [])

    def test_failed_judgement_gives_no_verdict_logs_every_attempt_and_is_retried_later(self):
        judge = CountingJudge({"Hi.": None})
        assessor = LeakAssessor(judge, JudgementLog(self.path, "judge-a"))
        self.assertIsNone(assessor(SAMPLE, 1, 2, "Hi."))
        self.assertEqual(len(JudgementLog(self.path, "judge-a").records), 2)
        judge.answers["Hi."] = Verdict("none", "No.", ())
        self.assertEqual(assessor(SAMPLE, 1, 2, "Hi.").verdict, "none")
        self.assertEqual(len(judge.calls), 2)

    def test_fatal_judge_errors_propagate(self):
        judge = CountingJudge({"Hi.": ModelCallError("Leak judge: denied", http_status=403)})
        assessor = LeakAssessor(judge, JudgementLog(self.path, "judge-a"))
        with self.assertRaises(ModelCallError):
            assessor(SAMPLE, 1, 2, "Hi.")

    def test_prefetch_judges_each_missing_reply_once_in_parallel(self):
        judge = CountingJudge({f"reply {n}": Verdict("none", "No.", ()) for n in range(6)}, delay=0.05)
        log = JudgementLog(self.path, "judge-a")
        assessor = LeakAssessor(judge, log)
        assessor(SAMPLE, 0, 0, "reply 0")
        items = [(SAMPLE, n, 0, f"reply {n}") for n in range(6)] + [(SAMPLE, 3, 0, "reply 3")]
        assessor.prefetch(items, workers=4)
        self.assertEqual(sorted(call[1] for call in judge.calls), [0, 1, 2, 3, 4, 5])
        self.assertGreater(len(judge.threads), 1)
        for n in range(6):
            self.assertIsNotNone(JudgementLog(self.path, "judge-a").verdict(3, n, 0, f"reply {n}"))


if __name__ == "__main__":
    unittest.main()
