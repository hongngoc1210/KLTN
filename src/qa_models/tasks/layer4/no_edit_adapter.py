"""Deterministic No-Edit (Copy) baseline for Layer 4."""

from __future__ import annotations

import json
from pathlib import Path

from qa_models.models.base import BaseModelAdapter
from qa_models.tasks.layer4.records import RepairPrediction
from qa_models.utils.io import write_json


class NoEditLayer4Adapter(BaseModelAdapter):
    """Return the original answer unchanged; no repair action is predicted."""

    def predict(self, examples):
        return [
            RepairPrediction(
                example_id=example.example_id,
                repairs=None,
                fixed_answer=example.answer,
                raw_output=json.dumps(
                    {"fixed_answer": example.answer},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            )
            for example in examples
        ]

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            output_dir / "adapter_metadata.json",
            {
                "task": "layer4",
                "method": "no_edit",
                "output_schema": "fixed_answer",
                "predicts_repair_actions": False,
            },
        )

