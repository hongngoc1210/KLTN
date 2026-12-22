"""Small, dependency-free helpers for reproducible QA ablations."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from qa_models.src.config_loader import load_config

SPLITS = {"train": "train_path", "dev": "validation_path", "test": "test_path"}
SPLIT_FILENAMES = {"train": "train.json", "dev": "dev.json", "test": "test.json"}
DATA_FIELDS = ("id_field", "context_field", "question_field", "answer_field", "label_field")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = (PROJECT_ROOT / "qa_models/outputs").resolve()


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def portable_path(path: Path) -> str:
    """Store paths inside src/ relative to src/ so configs work on local, Colab, and Kaggle."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def rebase_output_dir(original: Path, output_root: Path | None) -> Path:
    """Move a repo-default qa_models/outputs/... path under a custom output_root."""
    resolved = original.resolve()
    if output_root is None:
        return resolved
    target_root = output_root.resolve()
    try:
        relative = resolved.relative_to(DEFAULT_OUTPUT_ROOT)
    except ValueError:
        return resolved
    return (target_root / relative).resolve()


def normalize_run_dir(path: Path) -> Path:
    """Accept either a run directory containing artifacts/ or the artifacts/ dir itself."""
    resolved = path.resolve()
    return resolved.parent if resolved.name == "artifacts" else resolved


@dataclass(frozen=True)
class AblationPaths:
    data_dir: Path | None
    output_root: Path | None
    ablation_config_dir: Path
    report_dir: Path
    layer1_config: Path
    layer2_config: Path | None
    layer3_configs: tuple[Path, ...]
    layer4_config: Path
    optional_imbalance: bool
    pretrained_outputs: dict[str, Path]


def load_ablation_paths(path: Path) -> AblationPaths:
    raw = read_toml(path)
    paths_raw = raw.get("paths", {})
    models_raw = raw.get("models", {})
    pretrained_raw = raw.get("pretrained_outputs", {})

    data_dir_value = str(paths_raw.get("data_dir", "")).strip()
    output_root_value = str(paths_raw.get("output_root", "")).strip()
    ablation_config_dir = resolve_project_path(
        paths_raw.get("ablation_config_dir", "qa_models/configs/ablation")
    )
    report_dir = resolve_project_path(
        paths_raw.get("report_dir", "qa_models/reports/ablation")
    )
    layer1_config = resolve_project_path(
        models_raw.get("layer1_config", "qa_models/configs/layer1/viclsr.toml")
    )
    layer2_value = str(models_raw.get("layer2_config", "qa_models/configs/layer2/xlmr_large.toml")).strip()
    layer2_config = resolve_project_path(layer2_value) if layer2_value else None
    layer3_raw = models_raw.get("layer3_configs", ["qa_models/configs/layer3/xlmr_large.toml"])
    if isinstance(layer3_raw, str):
        layer3_raw = [layer3_raw]
    layer3_configs = tuple(resolve_project_path(item) for item in layer3_raw)
    layer4_config = resolve_project_path(
        models_raw.get("layer4_config", "qa_models/configs/layer4/mt5_base.toml")
    )
    pretrained: dict[str, Path] = {}
    for key, value in pretrained_raw.items():
        text = str(value).strip()
        if text:
            pretrained[key] = normalize_run_dir(resolve_project_path(text))
    return AblationPaths(
        data_dir=resolve_project_path(data_dir_value) if data_dir_value else None,
        output_root=resolve_project_path(output_root_value) if output_root_value else None,
        ablation_config_dir=ablation_config_dir,
        report_dir=report_dir,
        layer1_config=layer1_config,
        layer2_config=layer2_config,
        layer3_configs=layer3_configs,
        layer4_config=layer4_config,
        optional_imbalance=bool(models_raw.get("optional_imbalance", False)),
        pretrained_outputs=pretrained,
    )


def _layer_score(layer: str, metrics: dict) -> float | None:
    if not isinstance(metrics, dict):
        return None
    if layer in {"layer1", "layer3"}:
        value = metrics.get("macro_f1")
        return float(value) if isinstance(value, (int, float)) else None
    if layer == "layer2":
        value = metrics.get("macro_f1")
        return float(value) if isinstance(value, (int, float)) else None
    if layer == "layer4":
        edit = metrics.get("edit_error") or metrics.get("edit") or {}
        value = edit.get("f0_5")
        return float(value) if isinstance(value, (int, float)) else None
    return None


def _match_trainable_config(layer: str, run_name: str, configs_root: Path) -> Path | None:
    layer_dir = configs_root / layer
    if not layer_dir.is_dir():
        return None
    normalized = run_name.lower()
    candidates = []
    for path in sorted(layer_dir.glob("*.toml")):
        cfg = load_config(path)
        if not cfg.training.enabled:
            continue
        if layer == "layer4" and cfg.model.params.get("input_mode", "span_only") != "span_only":
            continue
        stem = path.stem.lower()
        out_name = cfg.training.output_dir.name.lower()
        if normalized == out_name or normalized == stem:
            return path.resolve()
        if normalized.startswith(stem):
            candidates.append((len(stem), path.resolve()))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    return None


def select_best_model_configs(
    outputs_root: Path | None = None,
    configs_root: Path | None = None,
) -> dict[str, dict]:
    """Pick the highest-scoring trainable config per layer from saved metrics.json files."""
    out_root = (outputs_root or DEFAULT_OUTPUT_ROOT).resolve()
    cfg_root = (configs_root or (PROJECT_ROOT / "qa_models/configs")).resolve()
    selected: dict[str, dict] = {}
    for layer in ("layer1", "layer2", "layer3", "layer4"):
        layer_out = out_root / layer
        if not layer_out.is_dir():
            continue
        best = None
        for metrics_path in sorted(layer_out.rglob("metrics.json")):
            run_dir = metrics_path.parent
            cfg_path = _match_trainable_config(layer, run_dir.name, cfg_root)
            if cfg_path is None:
                continue
            with metrics_path.open(encoding="utf-8") as stream:
                score = _layer_score(layer, json.load(stream))
            if score is None:
                continue
            item = {"config": cfg_path, "run_dir": run_dir.resolve(), "score": score}
            if best is None or score > best["score"]:
                best = item
        if best is not None:
            selected[layer] = best
    return selected


def apply_paths_to_config(
    config,
    paths: AblationPaths,
    *,
    pretrained_key: str | None = None,
    override_data: bool = True,
):
    """Apply data_dir / output_root / pretrained_outputs overrides to an ExperimentConfig."""
    new_data = config.data
    if override_data and paths.data_dir is not None:
        # Never overwrite hypothesis-only empty-context datasets with full data_dir.
        if "hypothesis_only_data" not in str(config.data.train_path):
            new_data = replace(
                config.data,
                train_path=paths.data_dir / SPLIT_FILENAMES["train"],
                validation_path=paths.data_dir / SPLIT_FILENAMES["dev"],
                test_path=paths.data_dir / SPLIT_FILENAMES["test"],
            )
    if pretrained_key and pretrained_key in paths.pretrained_outputs:
        new_output = paths.pretrained_outputs[pretrained_key]
    else:
        new_output = rebase_output_dir(config.training.output_dir, paths.output_root)
    return replace(config, data=new_data, training=replace(config.training, output_dir=new_output))


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def data_manifest(config) -> dict:
    return {
        "fields": {name: getattr(config.data, name) for name in DATA_FIELDS},
        "splits": {
            split: {"path": str(getattr(config.data, field)),
                    "sha256": file_digest(getattr(config.data, field))}
            for split, field in SPLITS.items()
        },
    }


def require_same_data(configs) -> dict:
    """Copies are allowed only when all three files are byte-identical."""
    manifests = [data_manifest(config) for config in configs]
    reference = manifests[0]
    for config, current in zip(configs[1:], manifests[1:], strict=True):
        if current["fields"] != reference["fields"] or any(
            current["splits"][split]["sha256"] != reference["splits"][split]["sha256"]
            for split in SPLITS
        ):
            raise ValueError(f"Data freeze mismatch: {config.config_path}; "
                             "all layers must use identical train/dev/test and field mappings")
    return reference


def read_toml(path: Path) -> dict:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def toml_text(data: dict) -> str:
    """Serialize the scalar/list/table types used by experiment configs."""
    lines = []

    def scalar(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (str, int, float)):
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        if isinstance(value, list):
            return "[" + ", ".join(scalar(item) for item in value) + "]"
        raise TypeError(f"Unsupported TOML config value: {value!r}")

    def table(values, prefix=()):
        if prefix:
            lines.extend(["", "[" + ".".join(json.dumps(key) for key in prefix) + "]"])
        for key, value in values.items():
            if not isinstance(value, dict):
                lines.append(f"{json.dumps(key)} = {scalar(value)}")
        for key, value in values.items():
            if isinstance(value, dict):
                table(value, (*prefix, key))

    table(data)
    return "\n".join(lines).lstrip() + "\n"


def resolve_data_table(path: Path) -> dict:
    config = load_config(path)
    return {**{field: portable_path(getattr(config.data, field)) for field in SPLITS.values()},
            **{field: getattr(config.data, field) for field in DATA_FIELDS}}
