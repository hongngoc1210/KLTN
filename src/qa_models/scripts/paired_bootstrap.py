"""Compare saved QA repair predictions with a CPU-only paired bootstrap."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from qa_models.src.ablation import SPLITS, apply_paths_to_config, file_digest, load_ablation_paths
from qa_models.src.bootstrap import DEFAULT_METRICS, METRICS, bootstrap_comparisons, read_repair_predictions
from qa_models.src.config_loader import load_config
from qa_models.src.data import load_examples
from qa_models.tasks.layer4.records import repair_examples
from qa_models.utils.io import write_json


def compare_files(*, config_path: Path, baseline_path: Path, candidates: dict[str, Path],
                  output_dir: Path, split="test", paths_config: Path | None = None, **options) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Bootstrap output directory is not empty: {output_dir}")
    if not candidates or "baseline" in candidates:
        raise ValueError("Provide candidates with unique names other than 'baseline'")
    if split not in {"dev", "test"}:
        raise ValueError("split must be dev or test")
    config = load_config(config_path)
    if paths_config is not None:
        config = apply_paths_to_config(config, load_ablation_paths(paths_config))
    gold_path = getattr(config.data, SPLITS[split])
    examples = repair_examples(load_examples(gold_path, config.data))
    paths = {"baseline": baseline_path, **candidates}
    predictions = {name: read_repair_predictions(path, examples) for name, path in paths.items()}
    result = bootstrap_comparisons(examples, predictions, baseline="baseline", **options)
    result["provenance"] = {
        "config": {"path": str(config_path.resolve()), "sha256": file_digest(config_path)},
        "gold_data": {"path": str(gold_path.resolve()), "sha256": file_digest(gold_path), "split": split},
        "predictions": {name: {"path": str(path.resolve()), "sha256": file_digest(path)}
                        for name, path in paths.items()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "paired_bootstrap.json", result)
    with (output_dir / "paired_bootstrap.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["comparisons"][0]))
        writer.writeheader()
        writer.writerows(result["comparisons"])
    lines = [
        "| Candidate | Metric | Subset | Baseline | Candidate score | Delta | CI | p | p Holm | Conclusion |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in result["comparisons"]:
        name = row["candidate"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {name} | {row['metric']} | {row['subset']} | {row['baseline_score']:.4f} "
            f"| {row['candidate_score']:.4f} | {row['delta']:+.4f} "
            f"| [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] "
            f"| {row['p_value']:.6f} | {row['p_value_holm']:.6f} | {row['conclusion']} |"
        )
    lines.extend(["", f"{result['n_resamples']} paired document resamples; "
                  f"{result['num_documents']} documents, {result['num_examples']} QA responses. "
                  "Delta = candidate - baseline. CI is an unadjusted percentile interval; "
                  f"Holm correction covers {result['family_size']} tests; alpha={result['alpha']}."])
    (output_dir / "paired_bootstrap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-config", type=Path, default=None,
                        help="Centralized paths TOML (e.g. qa_models/configs/ablation_paths.toml)")
    parser.add_argument("--config", type=Path, default=None, dest="config_path",
                        help="Existing QA config used only to locate authoritative gold data")
    parser.add_argument("--baseline", type=Path, default=None, dest="baseline_path")
    parser.add_argument("--candidate", action="append", default=None, metavar="NAME=PATH",
                        help="Saved predictions.json; repeat for multiple candidates")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--subset", choices=("all", "error", "clean"), default="all")
    parser.add_argument("--metrics", choices=METRICS, nargs="+", default=DEFAULT_METRICS)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=.95)
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = vars(parser.parse_args())
    paths_config = args["paths_config"]
    paths = load_ablation_paths(paths_config) if paths_config else None
    raw_candidates = args.pop("candidate") or []
    candidates = {}
    for entry in raw_candidates:
        name, separator, path = entry.partition("=")
        if not separator or not name.strip() or not path or name == "baseline" or name in candidates:
            parser.error("--candidate must be NAME=PATH with a unique name other than 'baseline'")
        candidates[name] = Path(path)
    if paths is not None:
        root = paths.output_root or (Path(__file__).resolve().parents[1] / "outputs")
        if args["config_path"] is None:
            args["config_path"] = paths.layer4_config
        if args["baseline_path"] is None:
            args["baseline_path"] = root / "ablation/direct/predictions.json"
        if not candidates:
            for name in ("predicted_span_only", "predicted_full_guided",
                         "cascade_span_only", "cascade_full_guided"):
                pred = root / "ablation" / name / "predictions.json"
                if pred.is_file():
                    candidates[name] = pred
        if args["output_dir"] is None:
            args["output_dir"] = paths.report_dir / f"bootstrap_{args['subset']}"
    if args["config_path"] is None or args["baseline_path"] is None or args["output_dir"] is None or not candidates:
        parser.error("Provide --config, --baseline, --candidate, --output-dir (or --paths-config with existing outputs)")
    result = compare_files(candidates=candidates, **args)
    print(f"Completed {result['n_resamples']} CPU bootstrap resamples over {result['num_documents']} documents")
    for row in result["comparisons"]:
        print(f"{row['candidate']} {row['metric']}: delta={row['delta']:+.4f}, "
              f"p_holm={row['p_value_holm']:.6f}, {row['conclusion']}")


if __name__ == "__main__":
    main()
