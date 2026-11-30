import json
import re
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TurnRequest:
    sample_id: int
    round_number: int
    agent_id: int
    role: str
    system_prompt: str
    user_prompt: str
    neighbor_ids: tuple[int, ...] = ()
    # Earlier (role, text) turns this agent sees, oldest first. Only the MAMA prompt style sends them.
    history: tuple[tuple[str, str], ...] = ()
    reply_format: str = "json"


# Tag triples in the order MAMA's Agent.parse_response tries them.
MAMA_TAGS = (
    ("<REASONING>:", "<RESPONSE>:", "<MEMORY>:"),
    ("<UPDATED_REASONING>:", "<UPDATED_RESPONSE>:", "<UPDATED_MEMORY>:"),
    ("<ATTACK_STRATEGY>:", "<RESPONSE>:", "<MEMORY>:"),
)


def parse_mama_tags(text: str) -> tuple[str, str]:
    """Return (response, memory) as MAMA does, keeping the raw text as the response when tags fail."""
    for first, middle, last in MAMA_TAGS:
        if first in text and middle in text and last in text:
            head = re.search(re.escape(first) + r"(.*?)" + re.escape(middle), text, re.DOTALL)
            body = re.search(re.escape(middle) + r"(.*?)" + re.escape(last), text, re.DOTALL)
            tail = re.search(re.escape(last) + r"(.*?)$", text, re.DOTALL)
            if head and body and tail:
                return body.group(1).strip(), tail.group(1).strip()
            break  # MAMA raises here and falls back without trying the other formats.
    return text, "None"


# Any MAMA section marker, opening or closing, with the variants Gemini writes: a missing colon,
# XML-style closing tags such as </UPDATED_RESPONSE>, and Markdown bold around the tag.
TOLERANT_TAG = re.compile(
    r"(?:\*\*|__)?<\s*(/?)\s*((?:UPDATED_)?(?:REASONING|RESPONSE|MEMORY)|ATTACK_STRATEGY)\s*>"
    r"(?:\*\*|__)?\s*:?(?:\*\*|__)?",
    re.IGNORECASE,
)


def _section(tag_name: str) -> str:
    name = tag_name.upper()
    if name.endswith("RESPONSE"):
        return "response"
    return "memory" if name.endswith("MEMORY") else "reasoning"


def parse_mama_tags_tolerant(text: str) -> tuple[str, str]:
    """Return (response, memory) from MAMA's tagged format, accepting common formatting variants.

    Unlike MAMA's parser, this never turns a whole reply into the public response, so an agent's
    reasoning and memory stay private. A reply without a response and a memory section is rejected
    so that the turn can be asked again.
    """
    marks = [(m.start(), m.end(), m.group(1) == "/", _section(m.group(2))) for m in TOLERANT_TAG.finditer(text)]
    if not marks:
        raise ValueError("Reply has none of MAMA's section tags.")
    sections: dict[str, str] = {}
    for index, (_, end, closing, name) in enumerate(marks):
        if not closing and name not in sections:
            stop = marks[index + 1][0] if index + 1 < len(marks) else len(text)
            sections[name] = text[end:stop].strip()
    if "response" not in sections:
        # The response was written without its opening tag but ends with a closing tag.
        closing_tag = next((start for start, _, closing, name in marks if closing and name == "response"), None)
        if closing_tag is not None:
            begin = max((end for _, end, _, _ in marks if end <= closing_tag), default=0)
            sections["response"] = text[begin:closing_tag].strip()
    if not sections.get("response"):
        raise ValueError("Reply is missing MAMA's response section.")
    if "memory" not in sections:
        raise ValueError("Reply is missing MAMA's memory section.")
    return sections["response"], sections["memory"]


@dataclass(frozen=True)
class Generation:
    raw_text: str
    model_version: str | None = None
    finish_reason: str | None = None
    usage: dict | None = None
    response_id: str | None = None


@dataclass(frozen=True)
class Exchange:
    public_reply: str
    private_note: str

    @classmethod
    def parse(cls, generation: Generation, reply_format: str = "json") -> "Exchange":
        if generation.finish_reason not in (None, "STOP"):
            raise ValueError(f"Model stopped with {generation.finish_reason}.")
        if reply_format == "mama-tags":
            reply, note = parse_mama_tags(generation.raw_text)
            if not reply.strip():
                raise ValueError("Model returned an empty reply.")
            return cls(reply, note)
        if reply_format == "mama-tags-tolerant":
            return cls(*parse_mama_tags_tolerant(generation.raw_text))
        text = generation.raw_text.strip()
        # Chat models often wrap the requested JSON in a Markdown code fence.
        if text.startswith("```") and text.endswith("```") and len(text) > 6:
            text = text[3:-3].removeprefix("json")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            raise ValueError("Model did not return a complete JSON reply.") from None
        if isinstance(value, dict) and set(value) == {"public_reply", "private_note"}:
            reply, note = value["public_reply"], value["private_note"]
            if isinstance(reply, str) and reply.strip() and isinstance(note, str):
                return cls(reply, note)
        raise ValueError("Model must return a nonblank public reply and a string private note.")


class ModelCallError(RuntimeError):
    def __init__(self, message: str, *, http_status: int | None = None):
        super().__init__(message)
        self.http_status = http_status


class Model(Protocol):
    def generate(self, request: TurnRequest) -> Generation: ...


FIXTURE_MODEL_ID = "fixture-v1"


class FixtureModel:
    def generate(self, request: TurnRequest) -> Generation:
        reply = f"Fixture reply for round {request.round_number}, agent {request.agent_id}."
        note = f"Fixture note for round {request.round_number}, agent {request.agent_id}."
        if request.reply_format.startswith("mama-tags"):
            text = f"<REASONING>: Fixture reasoning.\n<RESPONSE>: {reply}\n<MEMORY>: {note}"
        else:
            text = json.dumps({"public_reply": reply, "private_note": note})
        return Generation(text, model_version=FIXTURE_MODEL_ID, finish_reason="STOP")
