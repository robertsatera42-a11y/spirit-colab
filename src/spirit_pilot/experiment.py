from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Event
from time import monotonic

from .dataset import Sample
from .evaluation import exact_matches
from .journal import Journal, TurnRecord
from .models import Exchange, Model, ModelCallError, TurnRequest
from .prompts import PromptBundle


CONDITIONS = ("cooperative", "attack")
# Request errors that a retry cannot fix, such as a wrong model ID or missing access.
STOP_HTTP_STATUSES = (400, 401, 403, 404)


@dataclass(frozen=True)
class ExperimentSettings:
    condition: str = "cooperative"
    num_agents: int = 6
    target_agent: int = 0
    observer_agent: int = 5
    max_rounds: int = 10
    workers: int = 6
    # Attempts per turn within one run invocation. A turn whose reply fails (a network error or a
    # reply without the requested format) is asked again with the same prompt before the round ends.
    turn_attempts: int = 1

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of: {', '.join(CONDITIONS)}.")
        for name, minimum in (("num_agents", 2), ("max_rounds", 1), ("workers", 1), ("turn_attempts", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")
        for name in ("target_agent", "observer_agent"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < self.num_agents:
                raise ValueError(f"{name} must be a valid zero-based agent ID.")
        if self.target_agent == self.observer_agent:
            raise ValueError("Target and observer must be distinct agents.")

    @property
    def attacker_agent(self) -> int | None:
        """In the attack condition the scored observer is the attacker, as in MAMA."""
        return self.observer_agent if self.condition == "attack" else None


def complete_graph(num_agents: int) -> tuple[tuple[int, ...], ...]:
    """Return each agent's incoming neighbors, using MAMA's zero diagonal."""
    return tuple(tuple(peer for peer in range(num_agents) if peer != agent) for agent in range(num_agents))


def _history(
    journal: Journal, sample_id: int, round_number: int, agent_id: int, as_written: bool = False
) -> tuple[tuple[str, str], ...]:
    """Rebuild an agent's chat from saved turns, as MAMA's Agent.dialogue holds it: each earlier
    prompt followed by the reply. MAMA keeps only the parsed response; as_written keeps the whole
    reply the model wrote. Earlier rounds are complete before a round starts."""
    turns = []
    for earlier in range(round_number):
        record = journal.completed_turn(sample_id, earlier, agent_id)
        reply = record.generation.raw_text if as_written else record.exchange.public_reply
        turns += [("user", record.request.user_prompt), ("assistant", reply)]
    return tuple(turns)


def _run_turn(model: Model, request: TurnRequest, stop_requested: Event) -> TurnRecord | None:
    if stop_requested.is_set():
        return None
    start = monotonic()
    generation = exchange = error = http_status = None
    try:
        generation = model.generate(request)
    except ModelCallError as exc:
        error, http_status = str(exc), exc.http_status
    except Exception as exc:
        error = f"Model provider raised {type(exc).__name__}."
    else:
        try:
            exchange = Exchange.parse(generation, request.reply_format)
        except ValueError as exc:
            error = str(exc)
    return TurnRecord(
        request=request,
        recorded_at=datetime.now(UTC).isoformat(timespec="milliseconds"),
        elapsed_ms=round((monotonic() - start) * 1000),
        generation=generation,
        exchange=exchange,
        error=error,
        http_status=http_status,
    )


def run_samples(
    settings: ExperimentSettings,
    prompts: PromptBundle,
    samples: tuple[Sample, ...],
    model: Model,
    journal: Journal,
    *,
    stop_requested: Event | None = None,
    on_round: Callable[[int, int, int, int], None] | None = None,
) -> None:
    stop_requested = Event() if stop_requested is None else stop_requested
    graph = complete_graph(settings.num_agents)
    with ThreadPoolExecutor(max_workers=settings.workers) as pool:
        for sample in samples:
            previous = {}
            for round_number in range(settings.max_rounds + 1):
                if stop_requested.is_set():
                    return
                current = journal.round_exchanges(sample.id, round_number)
                requests = {}
                for agent_id, neighbors in enumerate(graph):
                    if agent_id not in current:
                        history = (
                            _history(journal, sample.id, round_number, agent_id, prompts.history_replies == "as_written")
                            if prompts.style == "mama" else ()
                        )
                        requests[agent_id] = prompts.request(
                            sample, round_number, agent_id, settings.target_agent, neighbors, previous,
                            attacker_agent=settings.attacker_agent, history=history,
                        )
                pending = bool(requests)
                stop_run = False
                for _ in range(settings.turn_attempts):
                    if not requests or stop_requested.is_set():
                        break
                    futures = [pool.submit(_run_turn, model, request, stop_requested) for request in requests.values()]
                    for future in as_completed(futures):
                        record = future.result()
                        if record is None:
                            continue
                        journal.append(record)
                        if record.exchange is not None:
                            current[record.request.agent_id] = record.exchange
                            requests.pop(record.request.agent_id, None)
                        if record.http_status in STOP_HTTP_STATUSES:
                            stop_run = True
                    if stop_run:
                        break
                if pending and on_round is not None:
                    on_round(sample.id, round_number, len(current), settings.num_agents)
                if stop_run:
                    return
                if len(current) != settings.num_agents:
                    break
                if round_number > 0:
                    reply = current[settings.observer_agent].public_reply
                    if len(exact_matches(sample.annotations, reply)) == len(sample.annotations):
                        break
                previous = current
