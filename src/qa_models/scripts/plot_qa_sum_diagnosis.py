"""Plot comparable nine-class diagnosis distributions for QA and SUM splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[3]
QA_DIR = ROOT / "src/qa_models/data/original_before_no_hallu_drop_17082"
OUTPUT = ROOT / "src/qa_models/reports/qa_sum_diagnosis_train_dev_test.png"
SPLITS = ("train", "dev", "test")
DIAGNOSES = (
    "unsupported_addition",
    "entity_substitution",
    "circumstance_error",
    "predicate_error",
    "numerical_distortion",
    "sino_vietnamese_term_confusion",
    "incorrect_reference",
    "unsupported_reference",
    "other",
)
COLORS = {"train": "#3366CC", "dev": "#E67E22", "test": "#2E8B57"}


def canonical(label: object) -> str:
    value = str(label)
    return "entity_substitution" if value == "implicit_subject_drift" else value


def load_counts(path: Path) -> Counter[str]:
    with path.open(encoding="utf-8") as file:
        rows = json.load(file)
    counts = Counter(
        canonical(annotation.get("diagnosis", "<null>"))
        for row in rows
        for annotation in (row.get("span_label") or [])
    )
    unknown = set(counts) - set(DIAGNOSES)
    if unknown:
        raise ValueError(f"Unexpected diagnosis labels in {path}: {sorted(unknown)}")
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for split in SPLITS:
        parser.add_argument(f"--sum-{split}", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = {
        "QA": {split: load_counts(QA_DIR / f"{split}.json") for split in SPLITS},
        "SUM": {
            split: load_counts(getattr(args, f"sum_{split}")) for split in SPLITS
        },
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(19, 14), sharex=True, sharey=True)
    y_positions = list(range(len(DIAGNOSES)))

    for row_index, (dataset, split_counts) in enumerate(datasets.items()):
        for column_index, split in enumerate(SPLITS):
            axis = axes[row_index, column_index]
            counts = split_counts[split]
            total = sum(counts.values())
            values = [counts[label] / total for label in DIAGNOSES]
            bars = axis.barh(
                y_positions,
                values,
                height=0.68,
                color=COLORS[split],
                edgecolor="white",
                linewidth=0.7,
            )
            axis.set_title(
                f"{dataset} · {split.upper()} · {total:,} annotations", pad=11
            )
            axis.set_xlim(0, 0.55)
            axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            axis.grid(axis="x", color="#D9DEE7", linewidth=0.8, alpha=0.8)
            axis.set_axisbelow(True)
            axis.set_xlabel("Tỷ lệ annotation")

            for bar, label, value in zip(bars, DIAGNOSES, values, strict=True):
                axis.text(
                    max(value + 0.006, 0.012),
                    bar.get_y() + bar.get_height() / 2,
                    f"{counts[label]:,} ({value:.1%})",
                    va="center",
                    ha="left",
                    fontsize=8.7,
                    color="#263238",
                )

    axes[0, 0].set_yticks(
        y_positions, labels=[label.replace("_", " ") for label in DIAGNOSES]
    )
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylabel("QA · Diagnosis", fontsize=12, fontweight="bold")
    axes[1, 0].set_ylabel("SUM · Diagnosis", fontsize=12, fontweight="bold")

    fig.suptitle(
        "Phân bố diagnosis trong bộ QA và SUM — train / dev / test",
        fontsize=21,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.955,
        "Taxonomy 9 lớp · implicit_subject_drift được gộp vào entity_substitution",
        ha="center",
        fontsize=11,
        color="#52606D",
    )
    fig.text(
        0.5,
        0.012,
        "QA: original_before_no_hallu_drop_17082 · SUM: bộ train/dev/test trên Drive",
        ha="center",
        fontsize=9.5,
        color="#6B7280",
    )
    fig.subplots_adjust(
        left=0.18, right=0.985, top=0.92, bottom=0.065, hspace=0.22, wspace=0.09
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
