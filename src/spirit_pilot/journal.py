import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from .models import Exchange, Generation, TurnRequest


@dataclass(frozen=True)
class TurnRecord:
    request: TurnRequest
    recorded_at: str
    elapsed_ms: int
    generation: Generation | None = None
    exchange: Exchange | None = None
    error: str | None = None
    http_status: int | None = None

    @classmethod
    def from_json(cls, line: bytes) -> "TurnRecord":
        fields = json.loads(line)
        request = fields.pop("request")
        request["neighbor_ids"] = tuple(request["neighbor_ids"])
        if "history" in request:
            request["history"] = tuple(tuple(turn) for turn in request["history"])
        generation = fields.pop("generation")
        exchange = fields.pop("exchange")
        return cls(
            request=TurnRequest(**request),
            generation=Generation(**generation) if generation is not None else None,
            exchange=Exchange(**exchange) if exchange is not None else None,
            **fields,
        )


class Journal:
    """Append-only JSON Lines checkpoint with one writer per run directory."""

    def __init__(self, path: Path):
        self.path = path
        self.records: list[TurnRecord] = []
        self._exchanges: dict[tuple[int, int], dict[int, Exchange]] = {}
        self._completed: dict[tuple[int, int, int], TurnRecord] = {}
        self._partial_offset: int | None = None
        if path.exists():
            with path.open("rb") as stream:
                for number, line in enumerate(stream, start=1):
                    if not line.endswith(b"\n"):
                        self._partial_offset = stream.tell() - len(line)
                        break
                    try:
                        self._index(TurnRecord.from_json(line))
                    except (ValueError, TypeError, KeyError, AttributeError) as exc:
                        raise ValueError(f"Invalid turn log at line {number}.") from exc

    def _index(self, record: TurnRecord) -> None:
        if record.exchange is not None:
            request = record.request
            exchanges = self._exchanges.setdefault((request.sample_id, request.round_number), {})
            if request.agent_id in exchanges:
                raise ValueError("Turn log contains two completed exchanges for the same turn.")
            exchanges[request.agent_id] = record.exchange
            self._completed[(request.sample_id, request.round_number, request.agent_id)] = record
        self.records.append(record)

    def round_exchanges(self, sample_id: int, round_number: int) -> dict[int, Exchange]:
        return self._exchanges.get((sample_id, round_number), {}).copy()

    def completed_turn(self, sample_id: int, round_number: int, agent_id: int) -> TurnRecord:
        return self._completed[(sample_id, round_number, agent_id)]

    def append(self, record: TurnRecord) -> None:
        line = (json.dumps(asdict(record), ensure_ascii=False) + "\n").encode("utf-8")
        with self.path.open("ab") as stream:
            if self._partial_offset is not None:
                stream.truncate(self._partial_offset)
                self._partial_offset = None
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        self._index(record)
