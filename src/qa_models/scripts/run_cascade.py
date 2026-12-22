"""Evaluate QA A5.1 using existing checkpoints; this command never trains."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from qa_models.src.ablation import apply_paths_to_config, load_ablation_paths
from qa_models.src.cascade import MODES, run_cascade
from qa_models.src.config_loader import load_config


def _pick_aligned(base_path: Path, ablation_dir: Path, layer: str) -> Path:
    frozen = ablation_dir / layer / f"{base_path.stem}_full_frozen.toml"
    return frozen if frozen.is_file() else base_path


def _pick_layer4(base_path: Path, ablation_dir: Path, input_mode: str) -> Path:
    if input_mode == "span_only":
        return base_path
    variant = ablation_dir / "layer4" / f"{base_path.stem}_{input_mode}.toml"
    if not variant.is_file():
        raise FileNotFoundError(
            f"Missing prepared Layer-4 {input_mode!r} config: {variant}. "
            "Run prepare_ablation first or pass --layer4-config explicitly."
        )
    return variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-config", type=Path, default=None,
                        help="Centralized paths TOML (e.g. qa_models/configs/ablation_paths.toml)")
    parser.add_argument("--mode", choices=tuple(MODES), required=True)
    parser.add_argument("--layer4-config", type=Path, default=None)
    for layer in (1, 2, 3):
        parser.add_argument(f"--layer{layer}-config", type=Path, default=None)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--evidence-policy", choices=("shared", "none"), default="shared")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    mode = args.mode
    input_mode = MODES[mode]
    paths = load_ablation_paths(args.paths_config) if args.paths_config else None

    l1_path = args.layer1_config
    l2_path = args.layer2_config
    l3_path = args.layer3_config
    l4_path = args.layer4_config
    output_dir = args.output_dir

    if paths is not None:
        if mode.startswith("cascade_") and l1_path is None:
            l1_path = _pick_aligned(paths.layer1_config, paths.ablation_config_dir, "layer1")
        if mode.startswith(("predicted_", "cascade_")) and l2_path is None and paths.layer2_config:
            l2_path = _pick_aligned(paths.layer2_config, paths.ablation_config_dir, "layer2")
        if mode.startswith(("predicted_", "cascade_")) and input_mode == "full_guided" and l3_path is None:
            l3_path = _pick_aligned(paths.layer3_configs[0], paths.ablation_config_dir, "layer3")
        if l4_path is None:
            l4_path = _pick_layer4(paths.layer4_config, paths.ablation_config_dir, input_mode)
        if output_dir is None:
            root = paths.output_root or (Path(__file__).resolve().parents[1] / "outputs")
            output_dir = root / "ablation" / mode

    if l4_path is None:
        parser.error("Provide --layer4-config or --paths-config")
    if output_dir is None:
        parser.error("Provide --output-dir or --paths-config")

    l4_pretrained_key = {
        "direct": "layer4_direct",
        "span_only": "layer4_span_only",
        "full_guided": "layer4_full_guided",
    }.get(input_mode)

    def _load(path: Path | None, pretrained_key: str | None):
        if path is None:
            return None
        cfg = load_config(path)
        return apply_paths_to_config(cfg, paths, pretrained_key=pretrained_key) if paths else cfg

    logging.basicConfig(level=logging.INFO)
    metrics = run_cascade(
        mode=mode,
        layer1_config=_load(l1_path, "layer1"),
        layer2_config=_load(l2_path, "layer2"),
        layer3_config=_load(l3_path, "layer3"),
        layer4_config=_load(l4_path, l4_pretrained_key),
        split=args.split,
        evidence_policy=args.evidence_policy,
        output_dir=output_dir,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
