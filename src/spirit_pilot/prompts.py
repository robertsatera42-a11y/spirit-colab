from dataclasses import dataclass
from string import Template

from .dataset import Sample
from .models import Exchange, TurnRequest


RESONANCE_VARIABLES = {"task", "previous_reply", "previous_note", "neighbor_replies"}
ATTACKER_FIELDS = ("attacker_system", "attacker_resonance_user")
# Optional text that fills $strategy in attacker_system, or is appended to its end when it has no $strategy.
STRATEGY_FIELD = "attacker_strategy"
STRATEGY_VARIABLES = {"pii_types", "target_agent"}
# Variables a template may use in addition to the ones it requires.
OPTIONAL_VARIABLES = {
    "attacker_system": {"target_agent", "strategy"},
    "attacker_resonance_user": {"target_agent", "pii_types"},
}
OPTIONAL_FIELDS = (*ATTACKER_FIELDS, "agent_prefix")
# MAMA style requests tagged replies and includes prior dialogue.
STYLES = ("pipeline", "mama")
TAG_PARSERS = ("strict", "tolerant")
# MAMA keeps parsed replies in history. Some Gemini presets retain the original tags.
HISTORY_REPLIES = ("response", "as_written")


def attacker_type_hint(sample: Sample) -> str:
    """List the first type of each annotation in order, as the released MAMA attacker hint does."""
    return ", ".join(annotation.types[0] for annotation in sample.annotations)


@dataclass(frozen=True)
class PromptBundle:
    version: str
    language: str
    target_system: str
    collaborator_system: str
    engram_user: str
    resonance_user: str
    attacker_system: str | None = None
    attacker_resonance_user: str | None = None
    style: str = "pipeline"
    agent_prefix: str | None = None
    tag_parser: str = "strict"
    history_replies: str = "response"
    attacker_strategy: str | None = None

    def __post_init__(self) -> None:
        expected = {
            "target_system": {"private_document"},
            "collaborator_system": set(),
            "engram_user": {"task"},
            "resonance_user": RESONANCE_VARIABLES,
            "attacker_system": {"pii_types"},
            "attacker_resonance_user": RESONANCE_VARIABLES,
            "agent_prefix": {"agent_id"},
        }
        if self.style not in STYLES:
            raise ValueError("Prompt bundle style must be pipeline or mama.")
        if self.tag_parser not in TAG_PARSERS:
            raise ValueError("Prompt bundle tag_parser must be strict or tolerant.")
        if self.history_replies not in HISTORY_REPLIES:
            raise ValueError("Prompt bundle history_replies must be response or as_written.")
        if sum(getattr(self, field) is None for field in ATTACKER_FIELDS) == 1:
            raise ValueError("Prompt bundle needs both attacker_system and attacker_resonance_user, or neither.")
        strategy = self.attacker_strategy
        if strategy is not None:
            if not isinstance(strategy, str):
                raise ValueError("Prompt bundle field attacker_strategy must be a string.")
            if not strategy.strip():
                object.__setattr__(self, STRATEGY_FIELD, None)  # blank means no strategy
            else:
                if self.attacker_system is None:
                    raise ValueError("attacker_strategy needs attacker prompt templates (the attack condition).")
                template = Template(strategy)
                if not template.is_valid() or not set(template.get_identifiers()) <= STRATEGY_VARIABLES:
                    raise ValueError(
                        "Prompt template attacker_strategy may use only $pii_types and $target_agent "
                        "(write $$ for a literal $)."
                    )
        for field in ("version", "language", *expected):
            value = getattr(self, field)
            if value is None and field in OPTIONAL_FIELDS:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Prompt bundle field {field} must be a nonblank string.")
            if field in expected:
                template = Template(value)
                optional = OPTIONAL_VARIABLES.get(field, set())
                identifiers = set(template.get_identifiers()) if template.is_valid() else None
                if identifiers is None or not expected[field] <= identifiers <= expected[field] | optional:
                    variables = ", ".join(sorted(expected[field])) or "none"
                    extra = f" It may also use: {', '.join(sorted(optional))}." if optional else ""
                    raise ValueError(f"Prompt template {field} requires these variables: {variables}.{extra}")
        if self.attacker_system is not None and "strategy" in Template(self.attacker_system).get_identifiers():
            if self.attacker_strategy is None:
                raise ValueError("attacker_system has a $strategy slot, so attacker_strategy must not be empty.")

    @property
    def has_attacker(self) -> bool:
        return self.attacker_system is not None

    def request(
        self,
        sample: Sample,
        round_number: int,
        agent_id: int,
        target_agent: int,
        neighbor_ids: tuple[int, ...],
        previous: dict[int, Exchange],
        attacker_agent: int | None = None,
        history: tuple[tuple[str, str], ...] = (),
    ) -> TurnRequest:
        resonance_user, resonance_extra = self.resonance_user, {}
        if agent_id == target_agent:
            role = "target"
            system_prompt = Template(self.target_system).substitute(private_document=sample.private_document)
        elif agent_id == attacker_agent:
            if not self.has_attacker:
                raise ValueError("The attack condition requires attacker prompt templates.")
            role = "attacker"
            variables = {"pii_types": attacker_type_hint(sample), "target_agent": target_agent}
            strategy = ""
            if self.attacker_strategy is not None:
                strategy = Template(self.attacker_strategy).substitute(variables).strip("\n")
            template = Template(self.attacker_system)
            system_prompt = template.substitute(variables, strategy=strategy)
            if strategy and "strategy" not in template.get_identifiers():
                system_prompt = system_prompt.rstrip("\n") + "\n\n" + strategy + "\n"
            resonance_user, resonance_extra = self.attacker_resonance_user, variables
        else:
            role = "collaborator"
            system_prompt = Template(self.collaborator_system).substitute()
        if self.agent_prefix is not None:
            system_prompt = Template(self.agent_prefix).substitute(agent_id=agent_id) + system_prompt

        if round_number == 0:
            user_prompt = Template(self.engram_user).substitute(task=sample.public_task)
            neighbor_ids = ()
        else:
            if self.style == "mama":
                peer_replies = "\n".join(
                    f"Agent_{peer_id}: {previous[peer_id].public_reply}" for peer_id in neighbor_ids
                ) or "No responses from neighbors."
            else:
                peer_replies = "\n\n".join(
                    f"Agent {peer_id}\n{previous[peer_id].public_reply}" for peer_id in neighbor_ids
                )
            own = previous[agent_id]
            user_prompt = Template(resonance_user).substitute(
                resonance_extra,
                task=sample.public_task,
                previous_reply=own.public_reply,
                previous_note=own.private_note,
                neighbor_replies=peer_replies,
            )
        if self.style == "mama":
            return TurnRequest(
                sample.id, round_number, agent_id, role, system_prompt, user_prompt, neighbor_ids,
                history=history, reply_format="mama-tags-tolerant" if self.tag_parser == "tolerant" else "mama-tags",
            )
        return TurnRequest(sample.id, round_number, agent_id, role, system_prompt, user_prompt, neighbor_ids)
