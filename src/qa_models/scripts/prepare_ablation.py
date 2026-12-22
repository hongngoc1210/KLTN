"""Prepare A1.2/A3.1/A4.1 without training or modifying the original splits.

Run from src: python -m qa_models.scripts.prepare_ablation --help
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from qa_models.src.ablation import (
    SPLITS, SPLIT_FILENAMES, data_manifest, file_digest, load_ablation_paths,
    portable_path, read_toml, rebase_output_dir, resolve_data_table,
    select_best_model_configs, toml_text,
)
from qa_models.src.config_loader import load_config
from qa_models.src.data import load_examples
from qa_models.src.metrics import classification_metrics
from qa_models.utils.io import write_json

QA_ROOT = Path(__file__).resolve().parents[1]


def prepare(*, data_config: Path, layer1_config: Path, layer3_configs: list[Path],
            layer4_config: Path, destination: Path, optional_imbalance: bool = False,
            layer2_config: Path | None = None, data_dir: Path | None = None,
            output_root: Path | None = None) -> dict:
    """Generate isolated configs; refuse to overwrite a previous preparation."""
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Preparation directory is not empty: {destination}")
    source = load_config(data_config)
    if data_dir is not None:
        from dataclasses import replace
        resolved_dir = data_dir.resolve()
        source = replace(source, data=replace(
            source.data,
            train_path=resolved_dir / SPLIT_FILENAMES["train"],
            validation_path=resolved_dir / SPLIT_FILENAMES["dev"],
            test_path=resolved_dir / SPLIT_FILENAMES["test"],
        ))
    manifest = data_manifest(source)
    # Validate every frozen split before writing anything.
    split_examples = {split: load_examples(getattr(source.data, field), source.data)
                      for split, field in SPLITS.items()}
    if any(not examples for examples in split_examples.values()):
        raise ValueError("Frozen train/dev/test must not be empty")
    data = resolve_data_table(data_config)
    if data_dir is not None:
        for split, field in SPLITS.items():
            data[field] = portable_path(getattr(source.data, field))
    originals = [layer1_config, *layer3_configs, layer4_config]
    if layer2_config is not None:
        originals.append(layer2_config)
    for path, expected in [(layer1_config, "layer1"), (layer4_config, "layer4"),
                           *((path, "layer3") for path in layer3_configs),
                           *([(layer2_config, "layer2")] if layer2_config else [])]:
        config = load_config(path)
        if config.model.params.get("task", "layer1") != expected or not config.training.enabled:
            raise ValueError(f"Expected a trainable {expected} config: {path}")
    if load_config(layer4_config).model.params.get("input_mode", "span_only") != "span_only":
        raise ValueError("A4.1 requires a span_only Layer-4 baseline config")
    # Keep the established output namespace, but never reuse a baseline directory.
    output_roots = {
        rebase_output_dir(load_config(path).training.output_dir, output_root) for path in originals
    }
    mismatched_baselines = []
    for path in originals:
        cfg = load_config(path)
        if any(not getattr(cfg.data, field).is_file() for field in SPLITS.values()):
            mismatched_baselines.append(str(path.resolve()))
            continue
        baseline = data_manifest(cfg)
        if baseline["fields"] != manifest["fields"] or any(
            baseline["splits"][split]["sha256"] != manifest["splits"][split]["sha256"]
            for split in SPLITS
        ):
            mismatched_baselines.append(str(path.resolve()))
    jobs = []
    rendered = {}

    def variant(base_path, layer, suffix, *, params=None, training_params=None,
                hypothesis=False, experiment_id=None):
        base = load_config(base_path)
        raw = copy.deepcopy(read_toml(base_path))
        raw["data"] = dict(data)
        raw["model"]["name"] += "_" + suffix
        raw["model"].setdefault("params", {}).update(params or {})
        raw.setdefault("training", {})["seed"] = 42
        base_output = rebase_output_dir(base.training.output_dir, output_root)
        output_name = str(base_output)
        if layer == "layer3":
            output_name = output_name.removesuffix("_inverse_sqrt")
        output = Path(output_name + "_" + suffix).resolve()
        if output in output_roots or (output.exists() and any(output.iterdir())):
            raise FileExistsError(f"New training output must be unused: {output}")
        raw["training"]["output_dir"] = portable_path(output)
        raw["training"].setdefault("params", {}).update({
            "resume_from_checkpoint": False, "load_best_model_at_end": True,
            **(training_params or {}),
        })
        if hypothesis:
            for split, field in SPLITS.items():
                raw["data"][field] = portable_path(destination / "hypothesis_only_data" / f"{split}.json")
        path = destination / layer / f"{base_path.stem}_{suffix}.toml"
        if path in rendered:
            raise ValueError(f"Duplicate generated config name: {path}")
        rendered[path] = toml_text(raw)
        jobs.append({"id": experiment_id or (
                        "A1.2" if hypothesis else "A3.1" if layer == "layer3" else "A4.1"),
                     "config": str(path.resolve()), "output_dir": str(output),
                     "base_config": str(base_path.resolve()), "stage": "all",
                     "requires_training": True, "variant": suffix})
        return str(path.resolve())

    aligned_references = {}
    for path in originals:
        if str(path.resolve()) in mismatched_baselines:
            task = load_config(path).model.params.get("task", "layer1")
            aligned_references[str(path.resolve())] = variant(
                path, task, "full_frozen", experiment_id="reference_data_freeze",
            )

    variant(layer1_config, "layer1", "hypothesis_only", hypothesis=True)
    strategies = [("unweighted", "none", "none")]
    if optional_imbalance:
        strategies += [("balanced", "balanced", "none"),
                       ("weighted_sampling", "none", "inverse_sqrt")]
    for path in layer3_configs:
        for suffix, weighting, sampling in strategies:
            variant(path, "layer3", suffix, training_params={
                "class_weighting": weighting, "sampling_strategy": sampling,
                "class_weight_max_ratio": 10.0, "sampling_max_ratio": 10.0,
            })
    for mode in ("direct", "span_evidence", "full_guided", "full_guided_no_action"):
        variant(layer4_config, "layer4", mode, params={"input_mode": mode})

    for split, field in SPLITS.items():
        with getattr(source.data, field).open(encoding="utf-8") as stream:
            rows = json.load(stream)
        for row in rows:
            row[source.data.context_field] = ""
        write_json(destination / "hypothesis_only_data" / f"{split}.json", rows)
    for path, content in rendered.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    majority = Counter(example.label for example in split_examples["train"]).most_common(1)[0][0]
    result = {"seed": 42, "data_freeze": manifest, "jobs": jobs,
              "majority_baseline": {"label_from_train": majority, "test": classification_metrics(
                  [example.label for example in split_examples["test"]],
                  [majority] * len(split_examples["test"]),
              )},
              "source_configs": {str(path.resolve()): file_digest(path) for path in originals},
              "reused_baselines": {
                  "layer1_full": aligned_references.get(str(layer1_config.resolve()), str(layer1_config.resolve())),
                  **(
                      {"layer2_full": aligned_references.get(str(layer2_config.resolve()), str(layer2_config.resolve()))}
                      if layer2_config is not None else {}
                  ),
                  "layer3_inverse_sqrt": [
                      aligned_references.get(str(p.resolve()), str(p.resolve())) for p in layer3_configs
                  ],
                  "layer4_span_only": aligned_references.get(str(layer4_config.resolve()), str(layer4_config.resolve())),
              },
              "baseline_data_must_match_freeze": True,
              "baselines_with_different_data": mismatched_baselines,
              "aligned_reference_configs": aligned_references}
    write_json(destination / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-config", type=Path, default=None,
                        help="Centralized paths TOML (e.g. qa_models/configs/ablation_paths.toml)")
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--layer1-config", type=Path, default=None)
    parser.add_argument("--layer2-config", type=Path, default=None)
    parser.add_argument("--layer3-config", type=Path, action="append", dest="layer3_configs")
    parser.add_argument("--layer4-config", type=Path, default=None)
    parser.add_argument("--destination", type=Path, default=None)
    parser.add_argument("--optional-imbalance", action="store_true", default=None)
    parser.add_argument("--auto-select-best", action="store_true",
                        help="Automatically pick highest-scoring trainable model per layer from output_root")
    args = parser.parse_args()
    paths = load_ablation_paths(args.paths_config) if args.paths_config else None
    output_root = args.output_root or (paths.output_root if paths else None)
    best = select_best_model_configs(output_root) if args.auto_select_best else {}
    if best:
        for layer, info in best.items():
            print(f"Auto-selected best {layer}: {info['config'].name} (score={info['score']:.4f} from {info['run_dir'].name})")
    data_config = args.data_config or (
        paths.layer3_configs[0] if paths and paths.layer3_configs else QA_ROOT / "configs/layer3/xlmr_large.toml"
    )
    layer1_config = args.layer1_config or (
        best["layer1"]["config"] if "layer1" in best else
        paths.layer1_config if paths else QA_ROOT / "configs/layer1/viclsr.toml"
    )
    layer2_config = args.layer2_config or (
        best["layer2"]["config"] if "layer2" in best else
        paths.layer2_config if paths else QA_ROOT / "configs/layer2/xlmr_large.toml"
    )
    layer3_configs = args.layer3_configs or (
        [best["layer3"]["config"]] if "layer3" in best else
        list(paths.layer3_configs) if paths else [QA_ROOT / "configs/layer3/xlmr_large.toml"]
    )
    layer4_config = args.layer4_config or (
        best["layer4"]["config"] if "layer4" in best else
        paths.layer4_config if paths else QA_ROOT / "configs/layer4/mt5_base.toml"
    )
    destination = args.destination or (paths.ablation_config_dir if paths else QA_ROOT / "configs/ablation")
    optional_imbalance = (
        args.optional_imbalance if args.optional_imbalance is not None
        else (paths.optional_imbalance if paths else False)
    )
    data_dir = args.data_dir or (paths.data_dir if paths else None)
    result = prepare(
        data_config=data_config,
        layer1_config=layer1_config,
        layer2_config=layer2_config,
        layer3_configs=layer3_configs,
        layer4_config=layer4_config,
        destination=destination,
        optional_imbalance=optional_imbalance,
        data_dir=data_dir,
        output_root=output_root,
    )
    print(f"Prepared {len(result['jobs'])} new training configs: {destination / 'manifest.json'}")
    for path in result["baselines_with_different_data"]:
        print(f"DATA FREEZE MISMATCH: {path}; train the aligned reference: "
              f"{result['aligned_reference_configs'][path]}")
    for job in result["jobs"]:
        print(job["id"], job["variant"], job["config"])


if __name__ == "__main__":
    main()
