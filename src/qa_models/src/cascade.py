"""Evaluate the six QA error-propagation settings using locked adapters.

Gold annotations live only in evaluation records. Inference records contain
dummy targets because some existing encoders still construct labeled datasets.
"""

from __future__ import annotations

import gc
import logging
import re
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from qa_models.src.ablation import SPLITS, file_digest, require_same_data
from qa_models.src.config_loader import load_adapter_class
from qa_models.src.data import load_examples
from qa_models.src.labels import normalize_label
from qa_models.src.metrics import classification_metrics
from qa_models.tasks.layer2.metrics import layer2_metrics
from qa_models.tasks.layer2.records import Layer2Item, Layer2Prediction
from qa_models.tasks.layer2.text_offsets import resolve_interval
from qa_models.tasks.layer3.labels import DIAGNOSIS_LABELS
from qa_models.tasks.layer3.records import DiagnosisExample, DiagnosisPrediction
from qa_models.tasks.layer4.metrics import normalize_text, repair_metrics
from qa_models.tasks.layer4.records import RepairError, RepairPrediction, repair_examples
from qa_models.utils.io import write_json

LOGGER = logging.getLogger("qa_models.cascade")
MODES = {
    "direct": "direct",
    "predicted_span_only": "span_only",
    "predicted_full_guided": "full_guided",
    "cascade_span_only": "span_only",
    "cascade_full_guided": "full_guided",
    "oracle_full_guided": "full_guided",
}


def predict_locked(config, examples):
    """Load one adapter at a time, without fitting or saving its artifacts."""
    if not examples:
        return []
    artifact = config.training.output_dir / "artifacts"
    if config.training.enabled and not artifact.is_dir():
        raise FileNotFoundError(f"Locked model artifact directory is missing: {artifact}")
    adapter = load_adapter_class(config.model.adapter)(config)
    try:
        adapter.load(artifact)
        return adapter.predict(examples)
    finally:
        del adapter
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _checked_predict(config, examples, record_type, predictor, timings, stage):
    start = perf_counter()
    rows = predictor(config, examples) if examples else []
    timings[stage] = {"seconds": perf_counter() - start, "num_inputs": len(examples)}
    if len(rows) != len(examples):
        raise ValueError(f"{stage}: adapter returned the wrong number of predictions")
    for example, row in zip(examples, rows, strict=True):
        if not isinstance(row, record_type) or row.example_id != example.example_id:
            raise ValueError(f"{stage}: prediction type or ID/order mismatch for {example.example_id}")
    return rows


def predicted_errors(example, prediction, *, evidence_policy="shared"):
    """Ground predictions without ever looking at gold spans or evidence.

    Generative item links are preserved. BIO encoders have no pair links:
    shared passes all predicted grounded evidence excerpts to each span; none
    passes null. No positional span/evidence pairing is invented.
    """
    if evidence_policy not in {"shared", "none"}:
        raise ValueError("evidence_policy must be shared or none")
    if prediction.parse_error:
        return (), {"layer2_parse_error": 1}
    issues = Counter()
    if prediction.items is not None:
        items = prediction.items
    else:
        if prediction.span_offsets and len(prediction.span_offsets) != len(prediction.spans):
            raise ValueError("Layer-2 span offsets must align with spans")
        if prediction.evidence_offsets and len(prediction.evidence_offsets) != len(prediction.evidence):
            raise ValueError("Layer-2 evidence offsets must align with evidence")
        evidence = []
        for index, value in enumerate(prediction.evidence):
            supplied = prediction.evidence_offsets[index] if prediction.evidence_offsets else None
            interval = resolve_interval(example.context, value, supplied)
            if interval is None:
                issues["layer2_ungrounded_evidence"] += 1
            else:
                evidence.append(example.context[slice(*interval)])
        shared = "\n".join(dict.fromkeys(evidence)) if evidence_policy == "shared" else ""
        items = tuple(Layer2Item(
            span, shared or None,
            prediction.span_offsets[index] if prediction.span_offsets else None,
        ) for index, span in enumerate(prediction.spans))
        # Shared excerpts may be disjoint and thus are not a single substring.
        errors = []
        seen = set()
        for item in items:
            interval = resolve_interval(example.answer, item.span, item.span_offset)
            if interval is None:
                issues["layer2_ungrounded_span"] += 1
                continue
            if interval in seen:
                continue
            seen.add(interval)
            errors.append(RepairError(len(errors), example.answer[slice(*interval)], interval, item.evidence))
        return tuple(errors), dict(issues)

    errors = []
    seen = set()
    for item in items:
        interval = resolve_interval(example.answer, item.span, item.span_offset)
        if interval is None:
            issues["layer2_ungrounded_span"] += 1
            continue
        if interval in seen:
            continue
        seen.add(interval)
        evidence = None
        if item.evidence is not None:
            offset = resolve_interval(example.context, item.evidence, item.evidence_offset)
            if offset is None:
                issues["layer2_ungrounded_evidence"] += 1
            else:
                evidence = example.context[slice(*offset)]
        errors.append(RepairError(len(errors), example.answer[slice(*interval)], interval, evidence))
    return tuple(errors), dict(issues)


def _binary_response_f1(source, l1_predictions) -> dict:
    """CH-Wang et al. (2024) response-level binary hallucination F1-R."""
    tp = fp = fn = tn = 0
    for example, row in zip(source, l1_predictions, strict=True):
        gold_hallu = example.label != "no_hallucination"
        pred_hallu = row.label != "no_hallucination"
        if gold_hallu and pred_hallu:
            tp += 1
        elif pred_hallu:
            fp += 1
        elif gold_hallu:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _syllable_token_set(answer: str, interval: tuple[int, int] | None,
                        syllables: list[tuple[int, int]]) -> set[int]:
    if interval is None:
        return set()
    start, end = interval
    return {index for index, (tok_start, tok_end) in enumerate(syllables)
            if tok_start < end and tok_end > start}


def _span_partial_credit_f1(source, complete_l2) -> dict:
    """CH-Wang et al. (2024) micro-averaged syllable partial-credit F1-S_p."""
    gold_recall_sum = 0.0
    pred_precision_sum = 0.0
    gold_span_total = 0
    pred_span_total = 0
    for example, prediction in zip(source, complete_l2, strict=True):
        syllables = [(m.start(), m.end()) for m in re.finditer(r"\S+", example.answer)]
        gold_sets: list[set[int]] = []
        for item in example.metadata.get("span_label", []):
            span = item.get("span")
            if isinstance(span, str) and span.strip():
                interval = resolve_interval(example.answer, span.strip(), item.get("span_offset"))
                tokens = _syllable_token_set(example.answer, interval, syllables)
                if tokens:
                    gold_sets.append(tokens)
        pred_sets: list[set[int]] = []
        if not prediction.parse_error:
            if prediction.items is not None:
                raw_spans = [(item.span, item.span_offset) for item in prediction.items]
            else:
                offsets = prediction.span_offsets or (None,) * len(prediction.spans)
                raw_spans = list(zip(prediction.spans, offsets, strict=True))
            seen_intervals = set()
            for span, offset in raw_spans:
                interval = resolve_interval(example.answer, span, offset)
                if interval is not None:
                    if interval in seen_intervals:
                        continue
                    seen_intervals.add(interval)
                pred_sets.append(_syllable_token_set(example.answer, interval, syllables))
        gold_union = set().union(*gold_sets) if gold_sets else set()
        pred_union = set().union(*pred_sets) if pred_sets else set()
        for gold_tokens in gold_sets:
            gold_span_total += 1
            gold_recall_sum += len(gold_tokens & pred_union) / len(gold_tokens)
        for pred_tokens in pred_sets:
            pred_span_total += 1
            if pred_tokens:
                pred_precision_sum += len(pred_tokens & gold_union) / len(pred_tokens)
    recall = gold_recall_sum / gold_span_total if gold_span_total else 0.0
    precision = pred_precision_sum / pred_span_total if pred_span_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "num_gold_spans": gold_span_total, "num_pred_spans": pred_span_total,
    }


def _guidance_flags(gold, errors, *, full_guided):
    """Observable mismatches, not causal attribution or oracle interventions."""
    expected = {error.span_offset: error for error in gold.errors}
    actual = {error.span_offset: error for error in errors}
    missing = expected.keys() - actual.keys()
    extra = actual.keys() - expected.keys()
    boundary = any(max(a[0], b[0]) < min(a[1], b[1]) for a in extra for b in missing)
    shared = expected.keys() & actual.keys()
    flags = {
        "layer2_missing_span": bool(missing),
        "layer2_extra_span": bool(extra),
        "layer2_boundary_mismatch": boundary,
    }
    if full_guided:
        flags["layer2_evidence_mismatch_on_exact_span"] = any(
            normalize_text(actual[offset].evidence or "") != normalize_text(expected[offset].evidence or "")
            for offset in shared
        )
        flags["layer3_diagnosis_mismatch_on_exact_span"] = any(
            actual[offset].diagnosis != expected[offset].diagnosis for offset in shared
        )
    return flags


def run_cascade(*, layer4_config, mode: str, output_dir: Path, layer1_config=None,
                layer2_config=None, layer3_config=None, split="test", evidence_policy="shared",
                predictor=predict_locked) -> dict:
    if mode not in MODES:
        raise ValueError(f"Unknown cascade mode {mode!r}; expected {tuple(MODES)}")
    if split not in {"dev", "test"}:
        raise ValueError("Cascade split must be dev or test")
    if evidence_policy not in {"shared", "none"}:
        raise ValueError("evidence_policy must be shared or none")
    input_mode = MODES[mode]
    if layer4_config.model.params.get("input_mode", "span_only") != input_mode:
        raise ValueError(f"{mode} requires the Layer-4 {input_mode!r} checkpoint/config")
    gated = mode.startswith("cascade_")
    predicted = mode.startswith(("predicted_", "cascade_"))
    full = input_mode == "full_guided"
    required = {"layer4": layer4_config}
    if gated:
        required["layer1"] = layer1_config
    if predicted:
        required["layer2"] = layer2_config
    if predicted and full:
        required["layer3"] = layer3_config
    for name, config in required.items():
        if config is None:
            raise ValueError(f"{mode} requires --{name}-config")
        if config.model.params.get("task", "layer1") != name:
            raise ValueError(f"Expected a {name} config: {config.config_path}")
    frozen = require_same_data(list(required.values()))
    output_dir = output_dir.resolve()
    for config in required.values():
        baseline = config.training.output_dir.resolve()
        if output_dir == baseline or baseline in output_dir.parents or output_dir in baseline.parents:
            raise ValueError("Cascade output must be separate from every model output directory")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Cascade output directory is not empty: {output_dir}")
    source = load_examples(getattr(layer4_config.data, SPLITS[split]), layer4_config.data)
    if not source:
        raise ValueError("Cascade evaluation split must not be empty")
    gold = repair_examples(source, input_mode=input_mode)
    # Only these sanitized records reach L1/L2. Empty annotations satisfy the
    # existing BIO encoder's dataset builder; no real target is exposed.
    inputs = [replace(example, label="no_hallucination", metadata={"span_label": []})
              for example in source]
    timings = {}
    l1_predictions = []
    active = {example.example_id for example in source}
    if gated:
        from qa_models.src.records import Prediction

        l1_predictions = _checked_predict(layer1_config, inputs, Prediction, predictor, timings, "layer1")
        l1_predictions = [replace(row, label=normalize_label(row.label)) for row in l1_predictions]
        active = {row.example_id for row in l1_predictions if row.label != "no_hallucination"}

    l2_predictions = []
    errors_by_id = {}
    issues_by_id = {example.example_id: {} for example in source}
    if predicted:
        selected = [example for example in inputs if example.example_id in active]
        l2_predictions = _checked_predict(layer2_config, selected, Layer2Prediction, predictor, timings, "layer2")
        for example, prediction in zip(selected, l2_predictions, strict=True):
            errors_by_id[example.example_id], issues_by_id[example.example_id] = predicted_errors(
                example, prediction, evidence_policy=evidence_policy,
            )
    if predicted and full:
        diagnosis_inputs = [DiagnosisExample(
            f"{example.example_id}::span:{error.span_id}", example.example_id, error.span_id,
            example.context, example.question, example.answer, error.span, error.span_offset,
            DIAGNOSIS_LABELS[0],  # unused dummy target; evidence is absent by contract
        ) for example in inputs for error in errors_by_id.get(example.example_id, ())]
        diagnoses = _checked_predict(layer3_config, diagnosis_inputs, DiagnosisPrediction,
                                     predictor, timings, "layer3")
        by_key = {}
        for example, row in zip(diagnosis_inputs, diagnoses, strict=True):
            label = row.label if not row.parse_error and row.label in DIAGNOSIS_LABELS else None
            by_key[(example.source_example_id, example.span_index)] = label
            if label is None:
                issues = issues_by_id[example.source_example_id]
                issues["layer3_parse_error"] = issues.get("layer3_parse_error", 0) + 1
        for example_id, errors in errors_by_id.items():
            errors_by_id[example_id] = tuple(replace(
                error, diagnosis=by_key[(example_id, error.span_id)]
            ) for error in errors)

    repair_inputs = []
    bypass = {}
    inference_errors = {}
    for example in gold:
        errors = example.errors if mode == "oracle_full_guided" else errors_by_id.get(example.example_id, ())
        if input_mode == "span_only":
            errors = tuple(replace(error, evidence=None, diagnosis=None) for error in errors)
        inference_errors[example.example_id] = errors
        if gated and example.example_id not in active:
            bypass[example.example_id] = "layer1_gate"
        elif input_mode != "direct" and not errors:
            bypass[example.example_id] = "empty_layer2_errors" if predicted else "empty_oracle_errors"
        else:
            repair_inputs.append(replace(example, errors=errors, gold_repairs=(),
                                         fixed_answer="", metadata={}))
    l4_predictions = _checked_predict(layer4_config, repair_inputs, RepairPrediction,
                                     predictor, timings, "layer4")
    # Never replace a malformed generated answer with the original answer.
    by_id = {row.example_id: row for row in l4_predictions}
    for example in gold:
        if example.example_id in bypass:
            by_id[example.example_id] = RepairPrediction(example.example_id, (), example.answer)
    predictions = [by_id[example.example_id] for example in gold]
    metrics = repair_metrics(gold, predictions)
    if mode != "oracle_full_guided":
        metrics.pop("action", None)
    if mode == "oracle_full_guided":
        metrics.pop("changed_detection", None)
    else:
        # The whole test/dev set is the primary end-to-end scope.
        metrics["edit"] = metrics["edit_all"]
    if gated:
        metrics["layer1"] = classification_metrics([example.label for example in source],
                                                   [row.label for row in l1_predictions])
        metrics["layer1_gate"] = _binary_response_f1(source, l1_predictions)
        metrics["f1_r"] = metrics["layer1_gate"]["f1"]
        metrics["layer1_macro_f1"] = metrics["layer1"]["macro_f1"]
    if predicted:
        # Gated rows remain in the L2 metric denominator as empty predictions.
        l2_by_id = {row.example_id: row for row in l2_predictions}
        complete = [l2_by_id.get(example.example_id, Layer2Prediction(example.example_id, (), ()))
                    for example in source]
        metrics["layer2"] = layer2_metrics(
            source, complete,
            iou_threshold=float(layer2_config.model.params.get("iou_match_threshold", 0.5)),
            relaxed_iou_threshold=float(layer2_config.model.params.get("relaxed_iou_threshold", 0.3)),
        )
        metrics["layer2_span_partial_credit"] = _span_partial_credit_f1(source, complete)
        metrics["f1_sp"] = metrics["layer2_span_partial_credit"]["f1"]
        metrics["layer2_span_iou_f1"] = metrics["layer2"]["span"]["f1"]

    l1_by_id = {row.example_id: row.label for row in l1_predictions}
    breakdown = Counter()
    rows = []
    for example, prediction in zip(gold, predictions, strict=True):
        errors = inference_errors[example.example_id]
        flags = {}
        if gated:
            blocked = example.example_id not in active
            flags.update(layer1_false_negative=blocked and example.is_error,
                         layer1_false_positive=not blocked and not example.is_error)
        if predicted and example.example_id in active:
            flags.update(_guidance_flags(example, errors, full_guided=full))
        flags.update({key: bool(value) for key, value in issues_by_id[example.example_id].items()})
        correct = not prediction.parse_error and prediction.fixed_answer is not None and (
            normalize_text(prediction.fixed_answer) == normalize_text(example.fixed_answer)
        )
        flags["layer4_parse_error"] = prediction.parse_error or prediction.fixed_answer is None
        if predicted or mode == "oracle_full_guided":
            guidance_correct = not any(_guidance_flags(example, errors, full_guided=full).values())
            flags["layer4_wrong_despite_correct_guidance"] = (
                example.example_id not in bypass and guidance_correct and not correct
            )
        breakdown.update(key for key, value in flags.items() if value)
        rows.append({**asdict(prediction), "source_example_id": example.example_id,
                     **example.metadata, "mode": mode, "is_error": example.is_error,
                     "answer": example.answer, "gold_fixed_answer": example.fixed_answer,
                     "gold_errors": [asdict(error) for error in example.errors],
                     "input_errors": [error.input_dict(input_mode) for error in errors],
                     "span_mapping": [{"span_id": error.span_id, "span_index": error.span_id,
                                       "span_offset": list(error.span_offset)} for error in errors],
                     "layer1_prediction": l1_by_id.get(example.example_id),
                     "bypass_reason": bypass.get(example.example_id),
                     "diagnostics": flags, "projection_issues": issues_by_id[example.example_id]})
    metrics.update({"task": "hallucination_repair", "evaluation_mode": mode,
                    "input_mode": input_mode, "split": split,
                    "action_macro_f1_applicable": mode == "oracle_full_guided",
                    "clean_subset_is_oracle_sanity_only": mode == "oracle_full_guided",
                    "error_propagation_breakdown": dict(breakdown),
                    "breakdown_policy": "nonexclusive_observed_mismatches_not_causal_attribution",
                    "bypass_counts": dict(Counter(bypass.values())),
                    "timings": timings, "evidence_policy": evidence_policy,
                    "timing_policy": "wall_clock_includes_adapter_load_and_predict_per_stage",
                    "mean_generated_chars": sum(len(row.raw_output or "") for row in l4_predictions)
                                            / len(l4_predictions) if l4_predictions else 0.0})
    provenance = {"mode": mode, "split": split, "data_freeze": frozen,
                  "configs": {name: {"path": str(config.config_path),
                                      "sha256": file_digest(config.config_path),
                                      "artifacts": str(config.training.output_dir / "artifacts"),
                                      "model": config.model.name}
                              for name, config in required.items()}}
    write_json(output_dir / "manifest.json", provenance)
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "predictions.json", rows)
    write_json(output_dir / "stage_predictions.json", {
        "layer1": [asdict(row) for row in l1_predictions],
        "layer2": [asdict(row) for row in l2_predictions],
        "layer3": [asdict(row) for row in diagnoses] if predicted and full else [],
    })
    LOGGER.info("%s: N=%d, edit_F0.5_all=%.4f", mode, len(gold), metrics["edit_all"]["f0_5"])
    return metrics
