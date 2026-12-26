"""Compute document-cluster test-set bootstrap 95% CIs for all QA models (Layers 1-4 & Cascade).

CPU-only script operating strictly on saved ``predictions.json`` files and the
authoritative frozen test split (``qa_final/test.json``). Uses additive
per-document sufficient statistics so every resampled score matches the exact
corpus metric definition without rerunning inference or span matching.

Usage (from ``src/``)::

    python -m qa_models.scripts.bootstrap_ci_all \\
      --paths-config qa_models/configs/ablation_paths.toml \\
      --n-resamples 10000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - pure-Python fallback when numpy is unavailable
    np = None

from qa_models.configs.schema import DataConfig
from qa_models.src.ablation import load_ablation_paths
from qa_models.src.data import load_examples
from qa_models.src.labels import LABELS, normalize_label
from qa_models.src.records import Example
from qa_models.tasks.layer2.metrics import layer2_metrics
from qa_models.tasks.layer2.records import Layer2Item, Layer2Prediction
from qa_models.tasks.layer3.labels import DIAGNOSIS_LABELS
from qa_models.tasks.layer4.labels import REPAIR_ACTIONS
from qa_models.tasks.layer4.metrics import _edits, _sari, normalize_text, preservation
from qa_models.utils.io import write_json


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _f_beta(tp: float, fp: float, fn: float, beta: float = 1.0) -> float:
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    b2 = beta * beta
    return (1.0 + b2) * p * r / (b2 * p + r) if (b2 * p + r) > 0 else 0.0


def _percentile(ordered: Sequence[float], q: float) -> float:
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    w = pos - lo
    return ordered[lo] * (1.0 - w) + ordered[hi] * w


def _run_document_bootstrap(
    doc_vectors: list[list[float]],
    evaluator: Callable[[Sequence[float]], dict[str, float]],
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
    batch_size: int = 512,
) -> dict[str, dict[str, float | str]]:
    """Resample document clusters with replacement and compute percentile CIs."""
    n_docs = len(doc_vectors)
    if n_docs < 2:
        raise ValueError("Document cluster bootstrap requires at least 2 distinct documents")
    dim = len(doc_vectors[0])
    total = [sum(vec[j] for vec in doc_vectors) for j in range(dim)]
    observed = evaluator(total)
    metric_names = list(observed.keys())
    draws: dict[str, list[float]] = {name: [] for name in metric_names}

    if np is not None:
        matrix = np.asarray(doc_vectors, dtype=np.float64)
        rng = np.random.default_rng(seed)
        probs = np.full(n_docs, 1.0 / n_docs, dtype=np.float64)
        for start in range(0, n_resamples, batch_size):
            size = min(batch_size, n_resamples - start)
            counts = rng.multinomial(n_docs, probs, size=size)
            totals = counts @ matrix
            for row in totals:
                scores = evaluator(row)
                for name in metric_names:
                    draws[name].append(float(scores[name]))
    else:
        rng_py = random.Random(seed)
        for _ in range(n_resamples):
            agg = [0.0] * dim
            for _ in range(n_docs):
                vec = doc_vectors[rng_py.randrange(n_docs)]
                for j in range(dim):
                    agg[j] += vec[j]
            scores = evaluator(agg)
            for name in metric_names:
                draws[name].append(float(scores[name]))

    tail = (1.0 - confidence) / 2.0
    out: dict[str, dict[str, float | str]] = {}
    for name in metric_names:
        vals = sorted(draws[name])
        score = float(observed[name])
        lo = float(_percentile(vals, tail))
        hi = float(_percentile(vals, 1.0 - tail))
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / max(1, len(vals) - 1)
        se = math.sqrt(var)
        out[name] = {
            "score": score,
            "ci_low": lo,
            "ci_high": hi,
            "se": se,
            "formatted": f"{score:.4f} [{lo:.4f}, {hi:.4f}]",
            "latex_pct": f"{score * 100:.2f}\\,[{lo * 100:.2f}, {hi * 100:.2f}]",
        }
    return out


# ---------------------------------------------------------------------------
# Per-layer sufficient-statistics extractors
# ---------------------------------------------------------------------------

def _classification_doc_vectors(
    rows: list[dict[str, Any]],
    *,
    labels: Sequence[str],
    gold_field: str,
    qa_to_doc: dict[str, str],
    normalize_fn: Callable[[str], str] | None = None,
    include_binary_f1_r: bool = False,
) -> tuple[list[list[float]], Callable[[Sequence[float]], dict[str, float]]]:
    k = len(labels)
    label_to_idx = {label: i for i, label in enumerate(labels)}
    # Vector layout: k*k confusion matrix + k invalid-prediction counts (+ 3 binary gate counts if L1)
    dim = k * k + k + (3 if include_binary_f1_r else 0)
    by_doc: dict[str, list[float]] = defaultdict(lambda: [0.0] * dim)

    for row in rows:
        sid = str(row.get("source_example_id", row.get("example_id", "")))
        doc_id = qa_to_doc[sid]
        vec = by_doc[doc_id]
        gold = str(row[gold_field])
        pred = row.get("label")
        if normalize_fn is not None:
            gold = normalize_fn(gold)
            pred = normalize_fn(str(pred)) if pred is not None else None
        g_idx = label_to_idx[gold]
        if pred in label_to_idx:
            p_idx = label_to_idx[pred]
            vec[g_idx * k + p_idx] += 1.0
        else:
            vec[k * k + g_idx] += 1.0
        if include_binary_f1_r:
            gold_h = gold != "no_hallucination"
            pred_h = pred is not None and pred != "no_hallucination"
            base = k * k + k
            if gold_h and pred_h:
                vec[base] += 1.0      # tp
            elif pred_h:
                vec[base + 1] += 1.0  # fp
            elif gold_h:
                vec[base + 2] += 1.0  # fn

    def evaluate(vec: Sequence[float]) -> dict[str, float]:
        total = 0.0
        correct = 0.0
        f1s: list[float] = []
        supports: list[float] = []
        for g in range(k):
            tp = float(vec[g * k + g])
            support = sum(float(vec[g * k + p]) for p in range(k)) + float(vec[k * k + g])
            pred_cnt = sum(float(vec[r * k + g]) for r in range(k))
            p = _safe_div(tp, pred_cnt)
            r = _safe_div(tp, support)
            f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
            f1s.append(f1)
            supports.append(support)
            total += support
            correct += tp
        res = {
            "accuracy": _safe_div(correct, total),
            "macro_f1": sum(f1s) / k if k else 0.0,
            "weighted_f1": _safe_div(sum(f * s for f, s in zip(f1s, supports)), total),
        }
        if include_binary_f1_r:
            base = k * k + k
            res["binary_f1_r"] = _f_beta(float(vec[base]), float(vec[base + 1]), float(vec[base + 2]), beta=1.0)
        return res

    return [by_doc[d] for d in sorted(by_doc)], evaluate


def _layer2_doc_vectors(
    rows: list[dict[str, Any]],
    examples_by_id: dict[str, Example],
    qa_to_doc: dict[str, str],
    *,
    iou_threshold: float = 0.5,
) -> tuple[list[list[float]], Callable[[Sequence[float]], dict[str, float]]]:
    # Vector layout:
    # [0]=span_tp, [1]=span_pred, [2]=span_gold,
    # [3]=ev_tp,   [4]=ev_pred,   [5]=ev_gold,
    # [6]=joint_em,[7]=count
    by_doc: dict[str, list[float]] = defaultdict(lambda: [0.0] * 8)

    for row in rows:
        eid = str(row["example_id"])
        example = examples_by_id[eid]
        raw_items = row.get("items")
        items = None
        if isinstance(raw_items, list):
            items = tuple(
                Layer2Item(
                    span=str(it["span"]),
                    evidence=str(it["evidence"]) if it.get("evidence") is not None else None,
                    span_offset=tuple(it["span_offset"]) if it.get("span_offset") is not None else None,
                    evidence_offset=tuple(it["evidence_offset"]) if it.get("evidence_offset") is not None else None,
                )
                for it in raw_items
            )
        pred = Layer2Prediction(
            example_id=eid,
            spans=tuple(str(x) for x in row.get("spans", [])),
            evidence=tuple(str(x) for x in row.get("evidence", [])),
            span_offsets=tuple(tuple(x) if x is not None else None for x in row.get("span_offsets", [])),
            evidence_offsets=tuple(tuple(x) if x is not None else None for x in row.get("evidence_offsets", [])),
            items=items,
            parse_error=bool(row.get("parse_error", False)),
        )
        m = layer2_metrics([example], [pred], iou_threshold=iou_threshold)
        vec = by_doc[qa_to_doc[eid]]
        span = m["span"]
        ev = m["evidence"]
        vec[0] += float(span["true_positive"])
        vec[1] += float(span["predicted_count"])
        vec[2] += float(span["gold_count"])
        vec[3] += float(ev["true_positive"])
        vec[4] += float(ev["predicted_count"])
        vec[5] += float(ev["gold_count"])
        vec[6] += float(m["joint_exact_match"])
        vec[7] += 1.0

    def evaluate(vec: Sequence[float]) -> dict[str, float]:
        span_f1 = _safe_div(2.0 * float(vec[0]), float(vec[1]) + float(vec[2]))
        ev_f1 = _safe_div(2.0 * float(vec[3]), float(vec[4]) + float(vec[5]))
        return {
            "macro_f1": 0.5 * (span_f1 + ev_f1),
            "span_f1": span_f1,
            "evidence_f1": ev_f1,
            "joint_exact_match": _safe_div(float(vec[6]), float(vec[7])),
        }

    return [by_doc[d] for d in sorted(by_doc)], evaluate


def _layer4_doc_vectors(
    rows: list[dict[str, Any]],
    qa_to_doc: dict[str, str],
    *,
    is_non_oracle_cascade: bool = False,
) -> tuple[list[list[float]], Callable[[Sequence[float]], dict[str, float]]]:
    # Vector layout (18 scalars + optional 20 action confusion scalars):
    # All:   [0]=all_tp, [1]=all_fp, [2]=all_fn, [3]=all_exact, [4]=all_n,
    #        [5]=chg_tp, [6]=chg_fp, [7]=chg_fn, [8]=chg_tn
    # Error: [9]=err_tp, [10]=err_fp, [11]=err_fn, [12]=err_exact, [13]=err_sari, [14]=err_pres, [15]=err_n
    # Clean: [16]=cln_exact, [17]=cln_pres, [18]=cln_n
    # Action (when applicable): [19..38] (4x4 conf + 4 invalid)
    action_to_idx = {a: i for i, a in enumerate(REPAIR_ACTIONS)}
    k_act = len(REPAIR_ACTIONS)
    has_actions = (
        not is_non_oracle_cascade
        and any(row.get("input_mode") not in {"direct", "full_guided_no_action"} for row in rows)
        and any(row.get("repairs") for row in rows)
    )
    dim = 19 + (k_act * k_act + k_act if has_actions else 0)
    by_doc: dict[str, list[float]] = defaultdict(lambda: [0.0] * dim)

    for row in rows:
        sid = str(row.get("source_example_id", row.get("example_id", "")))
        doc_id = str(row.get("doc_id") or qa_to_doc[sid])
        vec = by_doc[doc_id]
        answer = str(row["answer"])
        gold_fixed = str(row["gold_fixed_answer"])
        is_error = bool(row["is_error"])
        parse_error = bool(row.get("parse_error", False))
        pred_fixed = None if parse_error else row.get("fixed_answer")

        gold_edits = _edits(answer, gold_fixed)
        if pred_fixed is None:
            tp = fp = 0
            fn = len(gold_edits)
            exact = 0.0
            sari = 0.0
            pres = 0.0
            pred_changed = False
        else:
            pred_fixed = str(pred_fixed)
            pred_edits = _edits(answer, pred_fixed)
            tp = len(gold_edits & pred_edits)
            fp = len(pred_edits - gold_edits)
            fn = len(gold_edits - pred_edits)
            exact = float(normalize_text(pred_fixed) == normalize_text(gold_fixed))
            sari = float(_sari(answer, pred_fixed, gold_fixed)[0]) if is_error else 0.0
            pres = float(preservation(answer, pred_fixed))
            pred_changed = normalize_text(pred_fixed) != normalize_text(answer)

        gold_changed = normalize_text(gold_fixed) != normalize_text(answer)
        vec[0] += tp
        vec[1] += fp
        vec[2] += fn
        vec[3] += exact
        vec[4] += 1.0
        if gold_changed and pred_changed:
            vec[5] += 1.0
        elif pred_changed:
            vec[6] += 1.0
        elif gold_changed:
            vec[7] += 1.0
        else:
            vec[8] += 1.0

        if is_error:
            vec[9] += tp
            vec[10] += fp
            vec[11] += fn
            vec[12] += exact
            vec[13] += sari
            vec[14] += pres
            vec[15] += 1.0
        else:
            vec[16] += exact
            vec[17] += pres
            vec[18] += 1.0

        if has_actions and is_error:
            pred_by_span = {}
            if not parse_error and isinstance(row.get("repairs"), list):
                for item in row["repairs"]:
                    if isinstance(item, dict) and "span_id" in item:
                        pred_by_span[int(item["span_id"])] = item.get("repair_action")
            for gold_rep in row.get("gold_repairs") or []:
                g_act = gold_rep.get("repair_action")
                if g_act not in action_to_idx:
                    continue
                g_idx = action_to_idx[g_act]
                p_act = pred_by_span.get(int(gold_rep["span_id"]))
                if p_act in action_to_idx:
                    vec[19 + g_idx * k_act + action_to_idx[p_act]] += 1.0
                else:
                    vec[19 + k_act * k_act + g_idx] += 1.0

    def evaluate(vec: Sequence[float]) -> dict[str, float]:
        res = {
            "edit_f0_5_all": _f_beta(float(vec[0]), float(vec[1]), float(vec[2]), beta=0.5),
            "edit_f0_5_error": _f_beta(float(vec[9]), float(vec[10]), float(vec[11]), beta=0.5),
            "correction_accuracy_all": _safe_div(float(vec[3]), float(vec[4])),
            "correction_accuracy_error": _safe_div(float(vec[12]), float(vec[15])),
            "correction_accuracy_clean": _safe_div(float(vec[16]), float(vec[18])),
            "sari_error": _safe_div(float(vec[13]), float(vec[15])),
            "preservation_error": _safe_div(float(vec[14]), float(vec[15])),
            "preservation_clean": _safe_div(float(vec[17]), float(vec[18])),
            "changed_f1": _f_beta(float(vec[5]), float(vec[6]), float(vec[7]), beta=1.0),
        }
        if has_actions:
            f1s = []
            for g in range(k_act):
                tp_a = float(vec[19 + g * k_act + g])
                sup_a = sum(float(vec[19 + g * k_act + p]) for p in range(k_act)) + float(vec[19 + k_act * k_act + g])
                pred_a = sum(float(vec[19 + r * k_act + g]) for r in range(k_act))
                p_a = _safe_div(tp_a, pred_a)
                r_a = _safe_div(tp_a, sup_a)
                f1s.append(2.0 * p_a * r_a / (p_a + r_a) if (p_a + r_a) > 0 else 0.0)
            res["action_macro_f1"] = sum(f1s) / k_act
        return res

    return [by_doc[d] for d in sorted(by_doc)], evaluate


# ---------------------------------------------------------------------------
# Auto-discovery & reporting
# ---------------------------------------------------------------------------

def _detect_layer(sample_row: dict[str, Any], path: Path) -> str | None:
    if "gold_fixed_answer" in sample_row and "answer" in sample_row:
        parts = [p.lower() for p in path.parts]
        if "ablation" in parts and path.parent.name in {
            "direct", "predicted_span_only", "predicted_full_guided",
            "cascade_span_only", "cascade_full_guided", "oracle_full_guided",
        }:
            return "cascade"
        return "layer4"
    if "gold_diagnosis" in sample_row:
        return "layer3"
    if "spans" in sample_row and "evidence" in sample_row and "gold" in sample_row:
        return "layer2"
    if "gold_label" in sample_row:
        return "layer1"
    return None


PRIMARY_METRIC = {
    "layer1": ("macro_f1", "accuracy"),
    "layer2": ("macro_f1", "span_f1", "evidence_f1"),
    "layer3": ("macro_f1", "accuracy"),
    "layer4": ("edit_f0_5_error", "edit_f0_5_all", "sari_error", "correction_accuracy_error", "action_macro_f1"),
    "cascade": ("edit_f0_5_all", "edit_f0_5_error", "correction_accuracy_error", "correction_accuracy_clean", "sari_error", "changed_f1"),
}


def run_all(
    *,
    outputs_root: Path,
    test_data_path: Path,
    report_dir: Path,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
    include_variants: bool = False,
) -> list[dict[str, Any]]:
    data_cfg = DataConfig(
        train_path=test_data_path,
        validation_path=test_data_path,
        test_path=test_data_path,
        id_field="qa_id",
        context_field="content",
        question_field="question",
        answer_field="answer",
        label_field="label",
    )
    test_examples = load_examples(test_data_path, data_cfg)
    examples_by_id = {ex.example_id: ex for ex in test_examples}
    raw_test = json.loads(test_data_path.read_text(encoding="utf-8"))
    qa_to_doc = {str(r["qa_id"]): str(r["doc_id"]) for r in raw_test}

    pattern = "predictions*.json" if include_variants else "predictions.json"
    pred_files = sorted(outputs_root.rglob(pattern))
    results: list[dict[str, Any]] = []

    for pred_path in pred_files:
        if any(part.startswith(".") or part == "checkpoints" for part in pred_path.parts):
            continue
        rows = json.loads(pred_path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            continue
        layer = _detect_layer(rows[0], pred_path)
        if layer is None:
            continue

        rel_run = pred_path.parent.relative_to(outputs_root).as_posix()
        if pred_path.stem != "predictions":
            rel_run = f"{rel_run}/{pred_path.stem.removeprefix('predictions_')}"

        if layer == "layer1":
            doc_vecs, fn = _classification_doc_vectors(
                rows, labels=LABELS, gold_field="gold_label",
                qa_to_doc=qa_to_doc, normalize_fn=normalize_label, include_binary_f1_r=True,
            )
        elif layer == "layer2":
            doc_vecs, fn = _layer2_doc_vectors(rows, examples_by_id, qa_to_doc)
        elif layer == "layer3":
            doc_vecs, fn = _classification_doc_vectors(
                rows, labels=DIAGNOSIS_LABELS, gold_field="gold_diagnosis", qa_to_doc=qa_to_doc,
            )
        else:
            is_non_oracle = layer == "cascade" and pred_path.parent.name != "oracle_full_guided"
            doc_vecs, fn = _layer4_doc_vectors(rows, qa_to_doc, is_non_oracle_cascade=is_non_oracle)

        ci_metrics = _run_document_bootstrap(
            doc_vecs, fn, n_resamples=n_resamples, confidence=confidence, seed=seed,
        )
        entry = {
            "layer": layer,
            "run": rel_run,
            "predictions_path": str(pred_path.resolve()),
            "num_examples": len(rows),
            "num_documents": len(doc_vecs),
            "n_resamples": n_resamples,
            "confidence": confidence,
            "metrics": ci_metrics,
        }
        results.append(entry)
        first_metric = PRIMARY_METRIC[layer][0]
        print(f"[{layer:7s}] {rel_run:42s} | {first_metric}={ci_metrics[first_metric]['formatted']}")

    if not results:
        raise ValueError(f"No supported predictions.json files found under {outputs_root}")

    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "bootstrap_ci_all.json", {
        "method": "document_cluster_percentile_bootstrap",
        "cluster_field": "doc_id",
        "test_data": str(test_data_path.resolve()),
        "n_resamples": n_resamples,
        "confidence": confidence,
        "seed": seed,
        "runs": results,
    })

    # Flat CSV (one row per run x metric)
    with (report_dir / "bootstrap_ci_all.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "layer", "run", "metric", "score", "ci_low", "ci_high", "se",
            "formatted", "latex_pct", "num_examples", "num_documents", "n_resamples",
        ])
        for entry in results:
            for m_name, m_val in entry["metrics"].items():
                writer.writerow([
                    entry["layer"], entry["run"], m_name,
                    f"{m_val['score']:.6f}", f"{m_val['ci_low']:.6f}", f"{m_val['ci_high']:.6f}",
                    f"{m_val['se']:.6f}", m_val["formatted"], m_val["latex_pct"],
                    entry["num_examples"], entry["num_documents"], entry["n_resamples"],
                ])

    # Markdown & LaTeX tables grouped by layer
    md_lines = [
        f"# Test-Set Document-Cluster Bootstrap {int(confidence * 100)}% CI (B={n_resamples}, seed={seed})",
        "",
    ]
    tex_lines = [
        f"% Auto-generated document-cluster bootstrap {int(confidence * 100)}% CI (B={n_resamples}, seed={seed})",
        "",
    ]
    for layer in ("layer1", "layer2", "layer3", "layer4", "cascade"):
        group = [r for r in results if r["layer"] == layer]
        if not group:
            continue
        cols = [c for c in PRIMARY_METRIC[layer] if any(c in r["metrics"] for r in group)]
        md_lines.append(f"## {layer.upper()}")
        md_lines.append("| Run | " + " | ".join(cols) + " |")
        md_lines.append("| --- | " + " | ".join("---" for _ in cols) + " |")
        tex_lines.append(f"% === {layer.upper()} ===")
        for entry in group:
            vals = [entry["metrics"][c]["formatted"] if c in entry["metrics"] else "—" for c in cols]
            md_lines.append(f"| {entry['run']} | " + " | ".join(vals) + " |")
            tex_vals = [entry["metrics"][c]["latex_pct"] if c in entry["metrics"] else "--" for c in cols]
            safe_name = entry["run"].replace("_", "\\_")
            tex_lines.append(f"{safe_name} & " + " & ".join(tex_vals) + " \\\\")
        md_lines.append("")
        tex_lines.append("")

    (report_dir / "bootstrap_ci_all.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (report_dir / "bootstrap_ci_latex.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"\nSaved reports to {report_dir}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-config", type=Path, default=None,
                        help="Centralized paths TOML (e.g. qa_models/configs/ablation_paths.toml)")
    parser.add_argument("--outputs-root", type=Path, default=None)
    parser.add_argument("--test-data", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-variants", action="store_true",
                        help="Also compute CIs for predictions_<mode>.json (e.g. Layer-1 7-mode ablations)")
    args = parser.parse_args()

    outputs_root = args.outputs_root
    test_data = args.test_data
    output_dir = args.output_dir

    if args.paths_config is not None:
        paths = load_ablation_paths(args.paths_config)
        if outputs_root is None:
            outputs_root = paths.output_root or (Path(__file__).resolve().parents[1] / "outputs")
        if test_data is None and paths.data_dir is not None:
            test_data = paths.data_dir / "test.json"
        if output_dir is None:
            output_dir = paths.report_dir / "bootstrap_ci"

    if outputs_root is None:
        outputs_root = Path("qa_models/outputs")
    if test_data is None:
        test_data = Path("qa_models/data/qa_final/test.json")
    if output_dir is None:
        output_dir = Path("qa_models/reports/ablation/bootstrap_ci")

    run_all(
        outputs_root=outputs_root,
        test_data_path=test_data,
        report_dir=output_dir,
        n_resamples=args.n_resamples,
        confidence=args.confidence,
        seed=args.seed,
        include_variants=args.include_variants,
    )


if __name__ == "__main__":
    main()
