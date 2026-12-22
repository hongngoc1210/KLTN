"""Train and evaluate response-level Layer-4 hallucination repair."""

from __future__ import annotations

import logging
from dataclasses import asdict
from time import perf_counter

from qa_models.src.config_loader import load_adapter_class
from qa_models.src.data import load_examples
from qa_models.tasks.layer4.metrics import repair_metrics
from qa_models.tasks.layer4.records import RepairPrediction, repair_examples
from qa_models.utils.checkpoints import keep_best_artifact_and_last_checkpoint
from qa_models.utils.io import write_json

LOGGER = logging.getLogger("qa_models.layer4")


def _input_mode(config) -> str:
    return str(config.model.params.get("input_mode", "span_only"))


def _validate_predictions(examples, predictions):
    if len(examples) != len(predictions):
        raise ValueError(f"Adapter returned {len(predictions)} predictions for {len(examples)} examples")
    for example, prediction in zip(examples, predictions, strict=True):
        if not isinstance(prediction, RepairPrediction):
            raise TypeError("Layer-4 adapters must return RepairPrediction objects")
        if prediction.example_id != example.example_id:
            raise ValueError(f"Prediction id mismatch: expected {example.example_id!r}")
    return predictions


def run_layer4_experiment(config, stage: str) -> dict:
    if stage not in {"train", "evaluate", "all"}:
        raise ValueError("stage must be train, evaluate, or all")
    if not config.training.enabled and config.model.method not in {
        "zero_shot", "few_shot", "no_edit"
    }:
        raise ValueError("Disabled training is only valid for zero/few-shot or no-edit configs")
    mode = _input_mode(config)
    adapter = load_adapter_class(config.model.adapter)(config)
    output_dir = config.training.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Layer 4 response repair: input_mode=%s, output=repair actions + fixed answer", mode)

    if stage in {"train", "all"}:
        if config.training.enabled:
            train = repair_examples(load_examples(config.data.train_path, config.data), input_mode=mode)
            validation = repair_examples(load_examples(config.data.validation_path, config.data), input_mode=mode)
            if not train or not validation:
                raise ValueError("Layer-4 training and validation splits must not be empty")
            adapter.fit(train, validation)
        adapter.save(output_dir / "artifacts")
        keep_best_artifact_and_last_checkpoint(
            config, output_dir / "artifacts", trainer=getattr(adapter, "trainer", None)
        )

    result = {"model": config.model.name, "stage": stage, "input_mode": mode}
    if stage in {"evaluate", "all"}:
        paths = {"train": config.data.train_path, "dev": config.data.validation_path,
                 "validation": config.data.validation_path, "test": config.data.test_path}
        if config.evaluation.split not in paths:
            raise ValueError("evaluation.split must be train, validation/dev, or test")
        examples = repair_examples(
            load_examples(paths[config.evaluation.split], config.data), input_mode=mode
        )
        if stage == "evaluate":
            adapter.load(output_dir / "artifacts")
            if not config.training.enabled:
                # Always persist prompt/demonstration/decoding metadata for zero/few-shot & no-edit runs.
                adapter.save(output_dir / "artifacts")
        predict_start = perf_counter()
        predictions = _validate_predictions(examples, adapter.predict(examples))
        predict_seconds = perf_counter() - predict_start
        metrics = repair_metrics(examples, predictions)
        predicts_actions = config.model.method != "no_edit" and (
            examples[0].requires_actions if examples else mode not in {"direct", "full_guided_no_action"}
        )
        if not predicts_actions:
            metrics.pop("action", None)
        oracle_guided = mode != "direct"
        if oracle_guided:
            # Behavioral changed/unchanged detection is only valid when gold spans are not provided.
            metrics.pop("changed_detection", None)
        metrics.update({
            "task": "hallucination_repair", "evaluation_mode": mode,
            "generates_repaired_answer": True,
            "generates_repair_actions": predicts_actions,
            "uses_gold_evidence": mode in {"span_evidence", "full_guided", "full_guided_no_action"},
            "uses_gold_diagnosis": mode in {"full_guided", "full_guided_no_action"},
            "clean_subset_is_oracle_sanity_only": oracle_guided,
            "prediction_seconds": predict_seconds,
            "mean_generated_chars": sum(len(row.raw_output or "") for row in predictions)
                                    / len(predictions) if predictions else 0.0,
            "timing_policy": "predict_wall_clock_includes_lazy_initialization",
        })
        write_json(output_dir / "metrics.json", metrics)
        if config.evaluation.save_predictions:
            rows = []
            for example, prediction in zip(examples, predictions, strict=True):
                row = asdict(prediction)
                row.update({
                    # Layer 2 is response-level; Layer 3 calls this local index
                    # ``span_index``. Layer 4 deliberately exposes the mapping
                    # while keeping its model contract named ``span_id``.
                    "source_example_id": example.source_example_id,
                    "input_mode": example.input_mode,
                    "input_errors": [
                        error.input_dict(example.input_mode) for error in example.errors
                    ],
                    "span_mapping": [
                        {
                            "span_id": error.span_id,
                            "span_index": error.span_id,
                            "span_offset": list(error.span_offset),
                        }
                        for error in example.errors
                    ],
                    "answer": example.answer,
                    "gold_repairs": [asdict(repair) for repair in example.gold_repairs],
                    "gold_fixed_answer": example.fixed_answer,
                    "is_error": example.is_error,
                    **example.metadata,
                })
                rows.append(row)
            write_json(output_dir / "predictions.json", rows)
        result["metrics"] = metrics
        LOGGER.info("Layer-4: edit_F0.5=%.4f exact(error)=%.4f parse_error=%.4f",
                    metrics["edit"]["f0_5"], metrics["correction_accuracy_error"],
                    metrics["parse_error_rate"])
    return result
