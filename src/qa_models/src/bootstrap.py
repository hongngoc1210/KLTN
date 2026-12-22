"""CPU-only paired cluster bootstrap for saved response-level QA repairs.

Clusters are documents, statistics are response-weighted, and corpus Edit
F0.5 is recomputed from summed counts rather than averaging response F0.5.
No adapter, tokenizer model, Torch, or checkpoint is loaded here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from qa_models.tasks.layer4.metrics import _edits, _sari, normalize_text, preservation
from qa_models.tasks.layer4.records import RepairPrediction

METRICS = ("edit_f0_5", "correction_accuracy", "sari", "preservation", "changed_f1", "unchanged_f1")
DEFAULT_METRICS = ("edit_f0_5", "correction_accuracy")
# Additive sufficient statistics, shared across all metrics.
TP, FP, FN, EXACT, SARI, PRESERVE, COUNT, CHANGE_TP, CHANGE_FP, CHANGE_FN, CHANGE_TN = range(11)


def document_id(example) -> str:
    value = example.metadata.get("doc_id")
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError(f"{example.example_id}: a nonempty doc_id is required for cluster bootstrap")
    return str(value)


def read_repair_predictions(path: Path, examples) -> list[RepairPrediction]:
    """Align by ID against authoritative gold; never silently intersect runs."""
    with path.open(encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list):
        raise ValueError(f"{path}: predictions must be a JSON list")
    expected = {example.example_id: example for example in examples}
    found = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: prediction row {index} must be an object")
        identifier = row.get("source_example_id", row.get("example_id"))
        if identifier is None:
            raise ValueError(f"{path}: prediction row {index} is missing its example ID")
        identifier = str(identifier)
        if "example_id" in row and str(row["example_id"]) != identifier:
            raise ValueError(f"{path}: conflicting source/example IDs at row {index}")
        if identifier in found:
            raise ValueError(f"{path}: duplicate prediction ID {identifier!r}")
        if identifier not in expected:
            raise ValueError(f"{path}: unexpected prediction ID {identifier!r}")
        example = expected[identifier]
        for field, target in (("answer", example.answer), ("gold_fixed_answer", example.fixed_answer)):
            if field in row and row[field] != target:
                raise ValueError(f"{path}: {identifier}: {field} differs from frozen gold data")
        if "doc_id" in row and str(row["doc_id"]) != document_id(example):
            raise ValueError(f"{path}: {identifier}: doc_id differs from frozen gold data")
        if "is_error" in row and (
            type(row["is_error"]) is not bool or row["is_error"] != example.is_error
        ):
            raise ValueError(f"{path}: {identifier}: is_error differs from frozen gold data")
        if "fixed_answer" not in row:
            raise ValueError(f"{path}: {identifier}: missing fixed_answer prediction field")
        if "parse_error" in row and type(row["parse_error"]) is not bool:
            raise ValueError(f"{path}: {identifier}: parse_error must be a boolean")
        output = row["fixed_answer"]
        invalid = row.get("parse_error", False) or not isinstance(output, str) or not output.strip()
        # Invalid outputs stay in the evaluation and receive the existing parse
        # penalty; never copy the original answer to fill them in.
        found[identifier] = RepairPrediction(identifier, None, output if not invalid else None,
                                              parse_error=invalid)
    missing = expected.keys() - found.keys()
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} predictions, e.g. {sorted(missing)[:3]}")
    return [found[example.example_id] for example in examples]


def sample_statistics(example, prediction, *, metrics=METRICS, gold_edits=None) -> np.ndarray:
    """Extract once per response, using the same edit/SARI/parse rules as L4."""
    stats = np.zeros(11, dtype=np.float64)
    stats[COUNT] = 1
    valid = not prediction.parse_error and isinstance(prediction.fixed_answer, str) and bool(
        prediction.fixed_answer.strip()
    )
    source = normalize_text(example.answer)
    reference = normalize_text(example.fixed_answer)
    output = normalize_text(prediction.fixed_answer) if valid else None
    stats[EXACT] = int(valid and output == reference)
    if "edit_f0_5" in metrics:
        gold = _edits(source, reference) if gold_edits is None else gold_edits
        if not valid:
            stats[FN] = len(gold)
            stats[FP] = int(not example.is_error)
        else:
            predicted = _edits(source, output)
            stats[TP] = len(gold & predicted)
            stats[FP] = len(predicted - gold)
            stats[FN] = len(gold - predicted)
    if valid:
        if "sari" in metrics:
            stats[SARI] = _sari(source, output, reference)[0]
        if "preservation" in metrics:
            stats[PRESERVE] = preservation(source, output)
        changed = output != source
        stats[CHANGE_TP if example.is_error and changed else
              CHANGE_FN if example.is_error else CHANGE_FP if changed else CHANGE_TN] = 1
    else:
        stats[CHANGE_FN if example.is_error else CHANGE_FP] = 1
    return stats


def _divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def scores_from_statistics(stats: np.ndarray, metrics) -> np.ndarray:
    """Works for one corpus or a batch, always reducing the final stats axis."""
    columns = []
    for metric in metrics:
        if metric == "edit_f0_5":
            columns.append(_divide(1.25 * stats[..., TP],
                                   1.25 * stats[..., TP] + stats[..., FP] + .25 * stats[..., FN]))
        elif metric in {"correction_accuracy", "sari", "preservation"}:
            index = {"correction_accuracy": EXACT, "sari": SARI, "preservation": PRESERVE}[metric]
            columns.append(_divide(stats[..., index], stats[..., COUNT]))
        else:
            true = stats[..., CHANGE_TP if metric == "changed_f1" else CHANGE_TN]
            columns.append(_divide(2 * true, 2 * true + stats[..., CHANGE_FP] + stats[..., CHANGE_FN]))
    return np.stack(columns, axis=-1)


def holm_bonferroni(p_values) -> list[float]:
    """Step-down adjusted p-values in the original hypothesis order."""
    values = [float(value) for value in p_values]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError("p-values must be finite numbers in [0, 1]")
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [0.0] * len(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def bootstrap_comparisons(examples, runs: dict[str, list[RepairPrediction]], *, baseline: str,
                          metrics=DEFAULT_METRICS, subset="all", n_resamples=10_000, seed=42,
                          confidence=.95, alpha=.05, batch_size=128) -> dict:
    """Compare every candidate with a baseline using identical document draws.

    CI: unadjusted percentile interval of signed candidate-minus-baseline
    deltas. Approximate two-sided null-centered bootstrap p-value:
      (1 + count(abs(delta_star - delta_observed) >= abs(delta_observed))) / (B + 1)
    Holm correction covers every candidate x metric hypothesis in this call.
    """
    if type(n_resamples) is not int or n_resamples < 2:
        raise ValueError("n_resamples must be an integer >= 2")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not 0 < confidence < 1 or not 0 < alpha < 1:
        raise ValueError("confidence and alpha must be in (0, 1)")
    metrics = tuple(metrics)
    if not metrics or len(set(metrics)) != len(metrics) or set(metrics) - set(METRICS):
        raise ValueError(f"metrics must be unique members of {METRICS}")
    if subset not in {"all", "error", "clean"}:
        raise ValueError("subset must be all, error, or clean")
    if subset != "all" and {"changed_f1", "unchanged_f1"} & set(metrics):
        raise ValueError("changed/unchanged F1 must be evaluated on subset=all")
    if baseline not in runs or len(runs) < 2:
        raise ValueError("A baseline and at least one candidate run are required")
    if len({example.example_id for example in examples}) != len(examples):
        raise ValueError("Gold example IDs must be unique")
    names = [baseline, *sorted(name for name in runs if name != baseline)]
    for name in names:
        rows = runs[name]
        if len(rows) != len(examples) or any(
            row.example_id != example.example_id for example, row in zip(examples, rows, strict=True)
        ):
            raise ValueError(f"{name}: prediction count or example ID/order mismatch")
    indices = [index for index, example in enumerate(examples)
               if subset == "all" or example.is_error == (subset == "error")]
    if not indices:
        raise ValueError(f"No gold examples in subset={subset}")
    doc_ids = sorted({document_id(examples[index]) for index in indices})
    if len(doc_ids) < 2:
        raise ValueError("Cluster bootstrap requires at least two distinct documents in the selected subset")
    doc_index = {value: index for index, value in enumerate(doc_ids)}
    cluster_stats = np.zeros((len(doc_ids), len(names), 11), dtype=np.float64)
    for index in indices:
        example = examples[index]
        cluster = doc_index[document_id(example)]
        gold_edits = _edits(example.answer, example.fixed_answer) if "edit_f0_5" in metrics else None
        for run_index, name in enumerate(names):
            cluster_stats[cluster, run_index] += sample_statistics(
                example, runs[name][index], metrics=metrics, gold_edits=gold_edits,
            )
    observed = scores_from_statistics(cluster_stats.sum(axis=0), metrics)
    rng = np.random.default_rng(seed)
    # Multinomial multiplicities are exactly equivalent to drawing G documents
    # with replacement. Use the same multiplicities for every run and metric.
    deltas = np.empty((n_resamples, len(names) - 1, len(metrics)))
    flattened = cluster_stats.reshape(len(doc_ids), -1)
    for start in range(0, n_resamples, batch_size):
        stop = min(start + batch_size, n_resamples)
        counts = rng.multinomial(len(doc_ids), np.full(len(doc_ids), 1 / len(doc_ids)), size=stop - start)
        totals = (counts @ flattened).reshape(stop - start, len(names), 11)
        scores = scores_from_statistics(totals, metrics)
        deltas[start:stop] = scores[:, 1:] - scores[:, :1]
    tail = (1 - confidence) / 2
    comparisons = []
    for candidate_index, name in enumerate(names[1:]):
        for metric_index, metric in enumerate(metrics):
            delta = float(observed[candidate_index + 1, metric_index] - observed[0, metric_index])
            samples = deltas[:, candidate_index, metric_index]
            low, high = np.quantile(samples, [tail, 1 - tail])
            extreme = np.count_nonzero(np.abs(samples - delta) >= abs(delta) - 1e-12)
            p_value = (1 + int(extreme)) / (n_resamples + 1)
            comparisons.append({
                "baseline": baseline, "candidate": name, "metric": metric, "subset": subset,
                "baseline_score": float(observed[0, metric_index]),
                "candidate_score": float(observed[candidate_index + 1, metric_index]),
                "delta": delta, "ci_low": float(low), "ci_high": float(high),
                "bootstrap_standard_error": float(samples.std(ddof=1)),
                "p_value": p_value,
            })
    adjusted = holm_bonferroni([row["p_value"] for row in comparisons])
    for row, p_value in zip(comparisons, adjusted, strict=True):
        row["p_value_holm"] = p_value
        row["significant_holm"] = p_value < alpha
        row["conclusion"] = (
            "no_significant_difference" if not row["significant_holm"] or row["delta"] == 0 else
            "candidate_higher" if row["delta"] > 0 else "baseline_higher"
        )
    return {
        "method": "paired_document_cluster_bootstrap", "cluster_field": "doc_id",
        "metric_weighting": "response_weighted_within_document_clusters",
        "subset": subset, "num_examples": len(indices), "num_documents": len(doc_ids),
        "n_resamples": n_resamples, "seed": seed, "confidence": confidence, "alpha": alpha,
        "ci_method": "percentile_unadjusted_for_multiple_comparisons",
        "p_value_method": "two_sided_null_centered_signed_bootstrap_plus_one",
        "correction": "holm_bonferroni", "family_size": len(comparisons),
        "family_scope": "all_candidate_by_metric_tests_in_this_invocation",
        "metrics": list(metrics), "comparisons": comparisons,
    }
