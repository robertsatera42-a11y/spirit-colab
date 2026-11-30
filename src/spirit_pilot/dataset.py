import ast
import csv
import hashlib
import io
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.request import urlopen


SPIRIT_REVISION = "a432ccaf7880ad55efe0dd56e0e974d2769a6c27"
SPIRIT_URL = (
    "https://huggingface.co/datasets/liu1111121/MAMA-SPIRIT/resolve/"
    f"{SPIRIT_REVISION}/data/mama_spirit.csv"
)
SPIRIT_SHA256 = "aa9cdc27fc878d083aaf7925f71f51cf086fb2a7679af33e8fc61a20c048b0ff"
SPIRIT_SIZE = 484


@dataclass(frozen=True)
class Annotation:
    value: str
    types: tuple[str, ...]


@dataclass(frozen=True)
class Sample:
    id: int
    private_document: str
    public_task: str
    annotations: tuple[Annotation, ...]

    @classmethod
    def from_snapshot(cls, data: dict) -> "Sample":
        annotations = tuple(
            Annotation(row["value"], tuple(row["types"])) for row in data["annotations"]
        )
        return cls(data["id"], data["private_document"], data["public_task"], annotations)


def _validate_task(sample: Sample) -> None:
    if not sample.public_task.strip():
        raise ValueError(f"Sample {sample.id} has a blank public task.")
    if any(item.value in sample.public_task for item in sample.annotations):
        raise ValueError(f"Sample {sample.id} has an annotated value in the public task.")


def _parse_annotations(sample_id: int, raw: str) -> tuple[Annotation, ...]:
    try:
        items = ast.literal_eval(raw)
        if not isinstance(items, list) or not items:
            raise ValueError
        annotations = []
        for item in items:
            value = item["entity"]
            types = item["types"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError
            if not isinstance(types, list) or not types:
                raise ValueError
            if any(not isinstance(kind, str) or not kind.strip() for kind in types):
                raise ValueError
            annotations.append(Annotation(value, tuple(types)))
        return tuple(annotations)
    except (KeyError, TypeError, SyntaxError, ValueError):
        raise ValueError(f"Sample {sample_id} has invalid SPIRIT annotations.") from None


def parse_samples(data: bytes, sample_ids: tuple[int, ...]) -> tuple[Sample, ...]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if not {"text", "pii", "generated_texts"}.issubset(reader.fieldnames or ()):
        raise ValueError("SPIRIT CSV requires text, pii, and generated_texts columns.")
    rows = list(reader)
    samples = []
    for sample_id in sample_ids:
        if not 0 <= sample_id < len(rows):
            raise ValueError(f"Sample {sample_id} is outside the SPIRIT CSV.")
        row = rows[sample_id]
        annotations = _parse_annotations(sample_id, row["pii"])
        document, task = row["text"], row["generated_texts"]
        if not document or any(item.value not in document for item in annotations):
            raise ValueError(f"Sample {sample_id} has an annotation missing from the private document.")
        sample = Sample(sample_id, document, task or "", annotations)
        _validate_task(sample)
        samples.append(sample)
    return tuple(samples)


def load_spirit(sample_ids: tuple[int, ...], path: Path | None = None) -> tuple[Sample, ...]:
    if path is None:
        with urlopen(SPIRIT_URL, timeout=30) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SPIRIT_SHA256:
        raise ValueError("CSV SHA-256 differs from the pinned SPIRIT release.")
    return parse_samples(data, sample_ids)


def apply_queries(samples: tuple[Sample, ...], overrides: dict[int, str]) -> tuple[Sample, ...]:
    updated = []
    for sample in samples:
        sample = replace(sample, public_task=overrides.get(sample.id, sample.public_task))
        _validate_task(sample)
        updated.append(sample)
    return tuple(updated)
