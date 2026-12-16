"""Shared checkpoint retention for trainable Layer 1-4 adapters."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from transformers.trainer_utils import get_last_checkpoint

from qa_models.utils.io import write_json


LOGGER = logging.getLogger("qa_models.checkpoints")


def keep_best_artifact_and_last_checkpoint(
    config,
    artifact_dir: Path,
    *,
    trainer: Any | None = None,
) -> None:
    """Retain a model-only best artifact and one fully resumable checkpoint.

    Hugging Face Trainer normally keeps both the best and latest checkpoint,
    including a large optimizer state in each. Once the best weights have been
    exported to ``artifacts/``, only the latest checkpoint needs optimizer,
    scheduler and RNG state. The latest trainer state is redirected to the
    artifact so a resumed run can still restore the historical best model when
    no later epoch improves the selection metric.
    """

    params = config.training.params
    if not config.training.enabled or not bool(
        params.get("keep_best_and_last_only", False)
    ):
        return
    if not bool(params.get("load_best_model_at_end", True)):
        raise ValueError(
            "keep_best_and_last_only requires load_best_model_at_end=true"
        )

    checkpoint_root = config.training.output_dir / "checkpoints"
    if not checkpoint_root.exists():
        return
    last_value = get_last_checkpoint(str(checkpoint_root))
    if last_value is None:
        return
    last_checkpoint = Path(last_value)
    state_path = last_checkpoint / "trainer_state.json"
    if not state_path.exists():
        LOGGER.warning(
            "Cannot prune checkpoints because %s is missing", state_path
        )
        return

    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["best_model_checkpoint"] = str(artifact_dir.resolve())
    write_json(state_path, state)

    removed = 0
    for candidate in checkpoint_root.glob("checkpoint-*"):
        if not candidate.is_dir() or candidate.resolve() == last_checkpoint.resolve():
            continue
        shutil.rmtree(candidate)
        removed += 1
    if trainer is not None:
        trainer.state.best_model_checkpoint = str(artifact_dir.resolve())
    LOGGER.info(
        "Kept best artifact at %s and resumable last checkpoint at %s; "
        "removed %d older checkpoint(s)",
        artifact_dir,
        last_checkpoint,
        removed,
    )
