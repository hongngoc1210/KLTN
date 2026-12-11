"""Plot the diagnosis distribution of the preserved old QA splits."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "src/qa_models/data/original_before_no_hallu_drop_17082"
OUTPUT = ROOT / "src/qa_models/reports/old_qa_diagnosis_train_dev_test.png"
SPLITS = ("train", "dev", "test")
COLORS = {"train": "#3366CC", "dev": "#E67E22", "test": "#2E8B57"}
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


def load_counts(split: str) -> Counter[str]:
    with (DATA_DIR / f"{split}.json").open(encoding="utf-8") as file:
        rows = json.load(file)
    counts = Counter(
        "entity_substitution"
        if annotation.get("diagnosis") == "implicit_subject_drift"
        else str(annotation.get("diagnosis", "<null>"))
        for row in rows
        for annotation in (row.get("span_label") or [])
    )
    unknown = set(counts) - set(DIAGNOSES)
    if unknown:
        raise ValueError(f"Unexpected diagnosis labels in {split}: {sorted(unknown)}")
    return counts


def main() -> None:
    counts = {split: load_counts(split) for split in SPLITS}
    diagnoses = list(DIAGNOSES)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(18, 9), sharex=True, sharey=True)
    y_positions = list(range(len(diagnoses)))

    for axis, split in zip(axes, SPLITS, strict=True):
        total = sum(counts[split].values())
        values = [counts[split][diagnosis] / total for diagnosis in diagnoses]
        bars = axis.barh(
            y_positions,
            values,
            height=0.68,
            color=COLORS[split],
            edgecolor="white",
            linewidth=0.7,
        )
        axis.set_title(f"{split.upper()}  ·  {total:,} annotations", pad=14)
        axis.set_xlabel("Tỷ lệ annotation")
        axis.set_xlim(0, 0.55)
        axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.grid(axis="x", color="#D9DEE7", linewidth=0.8, alpha=0.8)
        axis.set_axisbelow(True)

        for bar, diagnosis, value in zip(bars, diagnoses, values, strict=True):
            count = counts[split][diagnosis]
            label = f"{count:,}  ({value:.1%})"
            axis.text(
                max(value + 0.006, 0.012),
                bar.get_y() + bar.get_height() / 2,
                label,
                va="center",
                ha="left",
                fontsize=9.5,
                color="#263238",
            )

    axes[0].set_yticks(y_positions, labels=[d.replace("_", " ") for d in diagnoses])
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Diagnosis")

    fig.suptitle(
        "Phân bố diagnosis trong bộ QA cũ — train / dev / test",
        fontsize=20,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.935,
        "Đơn vị: annotation span · implicit_subject_drift được gộp vào entity_substitution",
        ha="center",
        fontsize=11,
        color="#52606D",
    )
    fig.text(
        0.5,
        0.015,
        "Nguồn: src/qa_models/data/original_before_no_hallu_drop_17082",
        ha="center",
        fontsize=9.5,
        color="#6B7280",
    )
    fig.subplots_adjust(left=0.19, right=0.985, top=0.88, bottom=0.09, wspace=0.09)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
