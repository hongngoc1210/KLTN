"""Response-level data contracts for Layer 4 hallucination repair."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from qa_models.src.records import Example
from qa_models.tasks.layer2.text_offsets import resolve_interval
from qa_models.tasks.layer4.labels import REPAIR_ACTIONS

INPUT_MODES = ("direct", "span_only", "span_evidence", "full_guided", "full_guided_no_action")


@dataclass(frozen=True)
class RepairError:
    span_id: int
    span: str
    span_offset: tuple[int, int]
    evidence: str | None = None
    diagnosis: str | None = None

    def input_dict(self, mode: str) -> dict[str, Any]:
        row: dict[str, Any] = {"span_id": self.span_id, "span": self.span}
        if mode in {"span_evidence", "full_guided", "full_guided_no_action"}:
            row["evidence"] = self.evidence
        if mode in {"full_guided", "full_guided_no_action"}:
            row["diagnosis"] = self.diagnosis
        return row


@dataclass(frozen=True)
class Repair:
    span_id: int
    repair_action: str

    def __post_init__(self) -> None:
        if self.repair_action not in REPAIR_ACTIONS:
            raise ValueError(f"Unknown repair_action: {self.repair_action!r}")


@dataclass(frozen=True)
class RepairExample:
    example_id: str
    context: str
    question: str
    answer: str
    errors: tuple[RepairError, ...]
    gold_repairs: tuple[Repair, ...]
    fixed_answer: str
    input_mode: str = "span_only"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source_example_id(self) -> str:
        return self.example_id

    @property
    def is_error(self) -> bool:
        return bool(self.errors)

    @property
    def requires_actions(self) -> bool:
        return self.input_mode not in {"direct", "full_guided_no_action"}

    def input_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "content": self.context, "question": self.question, "answer": self.answer,
        }
        if self.input_mode != "direct":
            payload["errors"] = [error.input_dict(self.input_mode) for error in self.errors]
        return payload


@dataclass(frozen=True)
class RepairPrediction:
    example_id: str
    repairs: tuple[Repair, ...] | None
    fixed_answer: str | None
    raw_output: str | None = None
    parse_error: bool = False
    error_message: str | None = None


def _nonempty_string(value: Any, *, field_name: str, example_id: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{example_id}: {field_name} must be a non-empty string")
    return value.strip()


def repair_examples(examples: Iterable[Example], *, input_mode: str = "span_only") -> list[RepairExample]:
    """Create one Layer-4 sample per complete QA/summary response."""
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")
    projected: list[RepairExample] = []
    for example in examples:
        annotations = example.metadata.get("span_label", [])
        if not isinstance(annotations, list):
            raise ValueError(f"{example.example_id}: span_label must be a list")
        errors: list[RepairError] = []
        repairs: list[Repair] = []
        for span_id, item in enumerate(annotations):
            if not isinstance(item, dict):
                raise ValueError(f"{example.example_id}: span_label[{span_id}] must be an object")
            span = _nonempty_string(item.get("span"), field_name=f"span_label[{span_id}].span",
                                    example_id=example.example_id)
            interval = resolve_interval(example.answer, span, item.get("span_offset"))
            if interval is None:
                raise ValueError(
                    f"{example.example_id}: span_label[{span_id}].span is not grounded "
                    "at the supplied/derived answer offset"
                )
            action = item.get("repair_action")
            if action not in REPAIR_ACTIONS:
                raise ValueError(f"{example.example_id}: invalid repair_action at span {span_id}")
            evidence = item.get("evidence")
            diagnosis = item.get("diagnosis")
            if evidence is not None and not isinstance(evidence, str):
                raise ValueError(f"{example.example_id}: evidence must be a string or null")
            if diagnosis is not None and not isinstance(diagnosis, str):
                raise ValueError(f"{example.example_id}: diagnosis must be a string or null")
            errors.append(RepairError(span_id, span, interval, evidence, diagnosis))
            repairs.append(Repair(span_id, action))
        fixed = _nonempty_string(example.metadata.get("fixed_answer", example.answer),
                                 field_name="fixed_answer", example_id=example.example_id)
        if errors and "fixed_answer" not in example.metadata:
            raise ValueError(f"{example.example_id}: erroneous sample is missing fixed_answer")
        projected.append(RepairExample(
            example.example_id, example.context, example.question, example.answer,
            tuple(errors), tuple(repairs), fixed, input_mode,
            {key: value for key, value in example.metadata.items()
             if key in {"doc_id", "chunk_id", "domain", "qa_id", "sum_id"}},
        ))
    return projected
