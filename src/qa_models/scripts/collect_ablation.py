"""Collect existing QA metrics into JSON/CSV/Markdown (no model loading)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from qa_models.src.ablation import load_ablation_paths
from qa_models.tasks.layer3.labels import DIAGNOSIS_LABELS
from qa_models.utils.io import write_json


def _get(row, *keys):
    for key in keys:
        if not isinstance(row, dict) or key not in row:
            return None
        row = row[key]
    return row


def metric_row(name, metrics, *, source, summary=None):
    row = {"run": name, "source": str(source), "mode": metrics.get("evaluation_mode"),
           "num_examples": metrics.get("num_examples"),
           "accuracy": metrics.get("accuracy"), "macro_f1": metrics.get("macro_f1"),
           "weighted_f1": metrics.get("weighted_f1"),
           "action_macro_f1": _get(metrics, "action", "macro_f1"),
           "f1_r": metrics.get("f1_r"),
           "layer1_macro_f1": metrics.get("layer1_macro_f1"),
           "f1_sp": metrics.get("f1_sp"),
           "layer2_span_iou_f1": metrics.get("layer2_span_iou_f1"),
           "edit_p_all": _get(metrics, "edit_all", "precision"),
           "edit_r_all": _get(metrics, "edit_all", "recall"),
           "edit_f0_5_all": _get(metrics, "edit_all", "f0_5"),
           "edit_p_error": _get(metrics, "edit_error", "precision"),
           "edit_r_error": _get(metrics, "edit_error", "recall"),
           "edit_f0_5_error": _get(metrics, "edit_error", "f0_5"),
           "correction_accuracy_error": metrics.get("correction_accuracy_error"),
           "correction_accuracy_clean": metrics.get("correction_accuracy_clean"),
           "preservation_error": metrics.get("preservation_error"),
           "preservation_clean": metrics.get("preservation_clean"),
           "sari_error": _get(metrics, "sari_error", "sari"),
           "changed_f1": _get(metrics, "changed_detection", "f1"),
           "unchanged_f1": _get(metrics, "changed_detection", "unchanged_f1"),
           "parse_error_rate": metrics.get("parse_error_rate"),
           "prediction_seconds": metrics.get("prediction_seconds"),
           "cascade_total_seconds": sum(stage["seconds"] for stage in metrics["timings"].values())
                                    if "timings" in metrics else None,
           "mean_generated_chars": metrics.get("mean_generated_chars"),
           "clean_is_oracle_sanity": metrics.get("clean_subset_is_oracle_sanity_only"),
           **{f"f1_{label}": _get(metrics, "per_class", label, "f1") for label in DIAGNOSIS_LABELS}}
    row.update({key: (summary or {}).get(key) for key in (
        "macro_f1_drop_from_full", "prediction_change_rate", "correct_prediction_disruption_rate",
    )})
    if metrics.get("action_macro_f1_applicable") is False or metrics.get("generates_repair_actions") is False:
        row["action_macro_f1"] = None
    return row


def collect(directories: list[Path], output_dir: Path):
    sources = sorted({path.resolve() for directory in directories for path in directory.rglob("metrics*.json")})
    if not sources:
        raise ValueError("No metrics*.json files found under the supplied run directories")
    rows = []
    for path in sources:
        with path.open(encoding="utf-8") as stream:
            metrics = json.load(stream)
        if not isinstance(metrics, dict) or "num_examples" not in metrics:
            continue
        summary = None
        suite = path.parent / "ablation_summary.json"
        mode = "full" if path.stem == "metrics" else path.stem.removeprefix("metrics_")
        if suite.exists():
            with suite.open(encoding="utf-8") as stream:
                summary = json.load(stream).get(mode)
        display_mode = metrics.get("evaluation_mode", mode)
        rows.append(metric_row(f"{path.parent.name}/{display_mode}", metrics, source=path, summary=summary))
    if not rows:
        raise ValueError("No supported QA metric objects found")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "ablation_results.json", rows)
    with (output_dir / "ablation_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Leave irrelevant columns in CSV/JSON, and keep the report readable.
    repair_table = any(row["edit_f0_5_all"] is not None for row in rows)
    columns = [key for key in rows[0] if key != "source" and (
        any(row[key] is not None for row in rows) or (repair_table and key == "action_macro_f1")
    )]

    def display(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines += ["| " + " | ".join(display(row[key]) for key in columns) + " |" for row in rows]
    (output_dir / "ablation_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-config", type=Path, default=None,
                        help="Centralized paths TOML (e.g. qa_models/configs/ablation_paths.toml)")
    parser.add_argument("--runs", type=Path, nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = load_ablation_paths(args.paths_config) if args.paths_config else None
    runs = args.runs
    output_dir = args.output_dir
    if paths is not None:
        if runs is None:
            root = paths.output_root or (Path(__file__).resolve().parents[1] / "outputs")
            candidates = [root / sub for sub in ("layer1", "layer3", "layer4", "ablation")]
            candidates.extend(paths.pretrained_outputs.values())
            runs = [item for item in dict.fromkeys(candidates) if item.exists()]
        if output_dir is None:
            output_dir = paths.report_dir
    if not runs:
        parser.error("Provide --runs or --paths-config pointing to existing output directories")
    if output_dir is None:
        parser.error("Provide --output-dir or --paths-config")
    rows = collect(runs, output_dir)
    print(f"Collected {len(rows)} results into {output_dir}")


if __name__ == "__main__":
    main()
