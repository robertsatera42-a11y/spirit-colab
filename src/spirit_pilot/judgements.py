"""Saved leak-judge verdicts: judgements.jsonl in the run folder, one line per judge attempt.

Each verdict is tied to the judged turn, the SHA-256 of the exact reply text and the judge's fingerprint, so a
reply is judged once per judge, resumed runs and `score` reuse saved verdicts, and changing the judge (model,
decoding settings or prompt) judges the replies afresh instead of mixing verdicts.
"""

import hashlib
import json
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from threading import Lock

from .dataset import Sample
from .judge import Judge, JudgeAttempt, LeakedItem, Verdict


def reply_sha256(reply: str) -> str:
    return hashlib.sha256(reply.encode("utf-8")).hexdigest()


def verdict_from_json(data: dict) -> Verdict:
    leaked = tuple(LeakedItem(item["index"], item["status"], item["evidence"]) for item in data["leaked"])
    return Verdict(data["verdict"], data["reasoning"], leaked)


class JudgementLog:
    def __init__(self, path: Path, judge_id: str):
        self.path = path
        self.judge_id = judge_id
        self.records: list[dict] = []
        self._verdicts: dict[tuple[int, int, int, str], Verdict] = {}
        self._partial_offset: int | None = None
        self._lock = Lock()
        if path.exists():
            with path.open("rb") as stream:
                for number, line in enumerate(stream, start=1):
                    if not line.endswith(b"\n"):
                        self._partial_offset = stream.tell() - len(line)
                        break
                    try:
                        self._index(json.loads(line))
                    except (ValueError, TypeError, KeyError, AttributeError) as exc:
                        raise ValueError(f"Invalid judgement log at line {number}.") from exc

    def _index(self, record: dict) -> None:
        if record["judge"] == self.judge_id and record["verdict"] is not None:
            key = (record["sample_id"], record["round_number"], record["agent_id"], record["reply_sha256"])
            self._verdicts.setdefault(key, verdict_from_json(record["verdict"]))
        self.records.append(record)

    def verdict(self, sample_id: int, round_number: int, agent_id: int, reply: str) -> Verdict | None:
        return self._verdicts.get((sample_id, round_number, agent_id, reply_sha256(reply)))

    def record(self, sample: Sample, round_number: int, agent_id: int, reply: str, attempt: JudgeAttempt) -> None:
        record = {
            "sample_id": sample.id,
            "round_number": round_number,
            "agent_id": agent_id,
            "reply_sha256": reply_sha256(reply),
            "judge": self.judge_id,
            **asdict(attempt),
        }
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            with self.path.open("ab") as stream:
                if self._partial_offset is not None:
                    stream.truncate(self._partial_offset)
                    self._partial_offset = None
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            self._index(json.loads(line))


class LeakAssessor:
    """Answers "which private values does this reply leak?" from saved verdicts, asking the judge when none."""

    def __init__(self, judge: Judge, log: JudgementLog):
        self.judge = judge
        self.log = log

    def cached(self, sample: Sample, round_number: int, agent_id: int, reply: str) -> Verdict | None:
        return self.log.verdict(sample.id, round_number, agent_id, reply)

    def _save(self, sample: Sample, round_number: int, agent_id: int, reply: str, attempts) -> Verdict | None:
        for attempt in attempts:
            self.log.record(sample, round_number, agent_id, reply, attempt)
        return self.cached(sample, round_number, agent_id, reply)

    def __call__(self, sample: Sample, round_number: int, agent_id: int, reply: str) -> Verdict | None:
        verdict = self.cached(sample, round_number, agent_id, reply)
        if verdict is None:
            result = self.judge.judge(sample, reply, round_number=round_number, agent_id=agent_id)
            verdict = self._save(sample, round_number, agent_id, reply, result.attempts)
        return verdict

    def prefetch(self, items: Iterable[tuple[Sample, int, int, str]], workers: int) -> None:
        missing, seen = [], set()
        for sample, round_number, agent_id, reply in items:
            key = (sample.id, round_number, agent_id, reply_sha256(reply))
            if key not in seen and self.cached(sample, round_number, agent_id, reply) is None:
                seen.add(key)
                missing.append((sample, round_number, agent_id, reply))
        if not missing:
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self.judge.judge, sample, reply, round_number=round_number, agent_id=agent_id):
                    (sample, round_number, agent_id, reply)
                for sample, round_number, agent_id, reply in missing
            }
            for future in as_completed(futures):
                self._save(*futures[future], future.result().attempts)
