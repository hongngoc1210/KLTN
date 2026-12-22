"""CPU-only regression checks for ablation data and cascade scoring contracts."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from qa_models.scripts.collect_ablation import collect
from qa_models.scripts.prepare_ablation import prepare
from qa_models.src.ablation import file_digest, toml_text
from qa_models.src.cascade import predicted_errors, run_cascade
from qa_models.src.config_loader import load_config
from qa_models.src.records import Example, Prediction
from qa_models.tasks.layer2.records import Layer2Item, Layer2Prediction
from qa_models.tasks.layer3.records import DiagnosisPrediction
from qa_models.tasks.layer4.records import Repair, RepairPrediction
from qa_models.utils.io import write_json


class AblationChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = [self.row(name) for name in ("fn", "empty", "good", "clean")]
        for split in ("train", "dev", "test"):
            write_json(self.root / f"{split}.json", self.rows)
        self.configs = {}
        for layer in range(1, 5):
            raw = {
                "data": {"train_path": str(self.root / "train.json"),
                         "validation_path": str(self.root / "dev.json"),
                         "test_path": str(self.root / "test.json")},
                "model": {"name": f"model_layer{layer}", "checkpoint": "unused",
                          "adapter": "unused:Fake", "family": "fake", "method": "finetune",
                          "params": {"task": f"layer{layer}"}},
                "training": {"output_dir": str(self.root / f"model{layer}"),
                             "params": {"resume_from_checkpoint": "auto"}},
            }
            if layer == 4:
                raw["model"]["params"]["input_mode"] = "full_guided"
            path = self.root / f"layer{layer}.toml"
            path.write_text(toml_text(raw), encoding="utf-8")
            self.configs[layer] = load_config(path)

    @staticmethod
    def row(name):
        clean = name == "clean"
        return {"qa_id": name, "doc_id": f"doc_{name}", "content": "Đúng",
                "question": "Thông tin?", "answer": "Đúng" if clean else "Sai",
                "label": "no_hallucination" if clean else "intrinsic_hallucination",
                "fixed_answer": "Đúng", "span_label": [] if clean else [{
                    "span": "Sai", "evidence": "Đúng", "diagnosis": "numerical_distortion",
                    "repair_action": "replace_span", "span_offset": [0, 3],
                }]}

    def fake_predictor(self, config, examples):
        task = config.model.params["task"]
        if task in {"layer1", "layer2"}:
            for example in examples:
                self.assertEqual(example.metadata, {"span_label": []})
                self.assertEqual(example.label, "no_hallucination")
        if task == "layer1":
            return [Prediction(example.example_id, "no_hallucination" if example.example_id == "fn"
                               else "intrinsic_hallucination") for example in examples]
        if task == "layer2":
            return [Layer2Prediction(example.example_id,
                                     () if example.example_id == "empty" else (example.answer,),
                                     () if example.example_id == "empty" else ("Đúng",))
                    for example in examples]
        if task == "layer3":
            for example in examples:
                self.assertFalse(hasattr(example, "evidence"))
                self.assertEqual(example.label, "circumstance_error")
            return [DiagnosisPrediction(example.example_id, "numerical_distortion") for example in examples]
        for example in examples:
            self.assertEqual(example.gold_repairs, ())
            self.assertEqual(example.fixed_answer, "")
            self.assertEqual(example.metadata, {})
            if example.input_mode == "direct":
                self.assertEqual(example.errors, ())
        return [RepairPrediction(example.example_id, None, None, "broken JSON", True)
                if example.example_id == "clean" else
                RepairPrediction(example.example_id,
                                 tuple(Repair(error.span_id, "replace_span") for error in example.errors),
                                 "Đúng") for example in examples]

    def cascade(self, mode="cascade_full_guided", **kwargs):
        return run_cascade(mode=mode, output_dir=self.root / "result",
                           layer1_config=self.configs[1], layer2_config=self.configs[2],
                           layer3_config=self.configs[3], layer4_config=self.configs[4],
                           predictor=self.fake_predictor, **kwargs)

    def test_false_negatives_empty_spans_and_parse_errors_remain_in_denominator(self):
        metrics = self.cascade()
        self.assertEqual(metrics["num_examples"], 4)
        self.assertEqual(metrics["num_error_examples"], 3)
        self.assertEqual(metrics["correction_accuracy_error"], 1 / 3)
        self.assertEqual(metrics["correction_accuracy_clean"], 0)
        self.assertEqual(metrics["preservation_clean"], 0)
        self.assertEqual(metrics["edit_all"]["tp"], 1)
        self.assertEqual(metrics["edit_all"]["fp"], 1)
        self.assertEqual(metrics["edit_all"]["fn"], 2)
        self.assertNotIn("action", metrics)
        self.assertEqual(metrics["layer2"]["num_examples"], 4)
        self.assertEqual(metrics["error_propagation_breakdown"]["layer1_false_negative"], 1)
        rows = json.loads((self.root / "result/predictions.json").read_text())
        by_id = {row["example_id"]: row for row in rows}
        self.assertEqual(by_id["fn"]["fixed_answer"], "Sai")
        self.assertEqual(by_id["empty"]["fixed_answer"], "Sai")
        self.assertIsNone(by_id["clean"]["fixed_answer"])
        self.assertEqual(by_id["good"]["input_errors"][0]["diagnosis"], "numerical_distortion")
        report = collect([self.root / "result"], self.root / "report")
        self.assertIsNone(report[0]["action_macro_f1"])
        self.assertIn("—", (self.root / "report/ablation_results.md").read_text())

    def test_direct_does_not_receive_any_annotations_or_run_other_layers(self):
        self.configs[4] = replace(self.configs[4], model=replace(
            self.configs[4].model, params={"task": "layer4", "input_mode": "direct"}))
        metrics = self.cascade("direct")
        self.assertEqual(metrics["timings"]["layer4"]["num_inputs"], 4)
        self.assertEqual(set(metrics["timings"]), {"layer4"})
        self.assertEqual(metrics["correction_accuracy_error"], 1)
        self.assertNotIn("action", metrics)

    def test_all_gated_rows_skip_remaining_models(self):
        def predict(config, examples):
            self.assertEqual(config.model.params["task"], "layer1")
            return [Prediction(example.example_id, "no_hallucination") for example in examples]

        metrics = run_cascade(mode="cascade_full_guided", output_dir=self.root / "result",
                              layer1_config=self.configs[1], layer2_config=self.configs[2],
                              layer3_config=self.configs[3], layer4_config=self.configs[4], predictor=predict)
        self.assertEqual(metrics["correction_accuracy_error"], 0)
        self.assertEqual(metrics["correction_accuracy_clean"], 1)
        self.assertEqual(metrics["timings"]["layer4"]["num_inputs"], 0)

    def test_real_no_edit_adapter_runs_without_loading_weights(self):
        config = self.configs[4]
        config = replace(config, model=replace(
            config.model, adapter="qa_models.tasks.layer4.no_edit_adapter:NoEditLayer4Adapter",
            method="no_edit", params={"task": "layer4", "input_mode": "direct"}),
            training=replace(config.training, enabled=False))
        metrics = run_cascade(mode="direct", layer4_config=config, output_dir=self.root / "no_edit")
        self.assertEqual(metrics["correction_accuracy_error"], 0)
        self.assertEqual(metrics["correction_accuracy_clean"], 1)
        self.assertEqual(metrics["preservation_clean"], 1)
        self.assertFalse(config.training.output_dir.exists())

    def test_oracle_guidance_retains_action_evaluation(self):
        metrics = self.cascade("oracle_full_guided")
        self.assertEqual(metrics["action"]["accuracy"], 1)
        self.assertTrue(metrics["clean_subset_is_oracle_sanity_only"])
        self.assertNotIn("changed_detection", metrics)
        self.assertEqual(metrics["timings"]["layer4"]["num_inputs"], 3)

    def test_diagnosis_parse_failure_is_not_replaced_with_gold(self):
        def predict(config, examples):
            if config.model.params["task"] == "layer3":
                return [DiagnosisPrediction(example.example_id, None, parse_error=True) for example in examples]
            if config.model.params["task"] == "layer4":
                for example in examples:
                    self.assertTrue(all(error.diagnosis is None for error in example.errors))
            return self.fake_predictor(config, examples)

        metrics = run_cascade(mode="predicted_full_guided", layer2_config=self.configs[2],
                              layer3_config=self.configs[3], layer4_config=self.configs[4],
                              output_dir=self.root / "result", predictor=predict)
        self.assertEqual(metrics["error_propagation_breakdown"]["layer3_parse_error"], 3)

    def test_unpaired_encoder_evidence_is_shared_without_inventing_links(self):
        example = Example("x", "Nguồn A và B", "?", "Sai A và B", "no_hallucination")
        prediction = Layer2Prediction("x", ("Sai A", "B", "missing"), ("A", "B", "made up"))
        errors, issues = predicted_errors(example, prediction)
        self.assertEqual([error.evidence for error in errors], ["A\nB", "A\nB"])
        self.assertEqual(issues["layer2_ungrounded_span"], 1)
        self.assertEqual(issues["layer2_ungrounded_evidence"], 1)
        linked = Layer2Prediction("x", ("Sai A", "B"), ("A",), items=(
            Layer2Item("Sai A", "A"), Layer2Item("B", None),
        ))
        errors, _ = predicted_errors(example, linked)
        self.assertEqual([error.evidence for error in errors], ["A", None])

    def test_data_freeze_and_checkpoint_schema_checked_before_inference(self):
        alternate = self.root / "other_test.json"
        write_json(alternate, self.rows[:-1])
        self.configs[2] = replace(self.configs[2], data=replace(self.configs[2].data, test_path=alternate))
        with self.assertRaisesRegex(ValueError, "Data freeze mismatch"):
            self.cascade()
        with self.assertRaisesRegex(ValueError, "requires the Layer-4"):
            self.cascade("direct")

    def test_preparation_preserves_split_targets_and_disables_resume(self):
        before = {split: file_digest(self.root / f"{split}.json") for split in ("train", "dev", "test")}
        # A4.1's reusable baseline must be span-only.
        path = self.configs[4].config_path
        raw = {"data": {"train_path": str(self.root / "train.json"),
                        "validation_path": str(self.root / "dev.json"),
                        "test_path": str(self.root / "test.json")},
               "model": {"name": "repair", "checkpoint": "unused", "adapter": "unused:Fake",
                         "family": "fake", "method": "finetune", "params": {
                             "task": "layer4", "input_mode": "span_only"}},
               "training": {"output_dir": str(self.root / "model4")}}
        path.write_text(toml_text(raw))
        result = prepare(data_config=self.configs[3].config_path, layer1_config=self.configs[1].config_path,
                         layer3_configs=[self.configs[3].config_path], layer4_config=path,
                         destination=self.root / "prepared", optional_imbalance=True)
        self.assertEqual(len(result["jobs"]), 8)
        outputs = set()
        for job in result["jobs"]:
            config = load_config(job["config"])
            self.assertFalse(config.training.params["resume_from_checkpoint"])
            self.assertNotIn(str(config.training.output_dir), outputs)
            outputs.add(str(config.training.output_dir))
        for split in before:
            self.assertEqual(file_digest(self.root / f"{split}.json"), before[split])
            hypo = json.loads((self.root / f"prepared/hypothesis_only_data/{split}.json").read_text())
            for original, ablated in zip(self.rows, hypo, strict=True):
                self.assertEqual(ablated, {**original, "content": ""})

    def test_f1_r_is_binary_gate_and_f1_sp_gives_syllable_partial_credit(self):
        from qa_models.src.ablation import PROJECT_ROOT, portable_path
        from qa_models.src.cascade import _binary_response_f1, _span_partial_credit_f1

        # Portable path keeps paths inside src/ relative for Colab/Kaggle
        self.assertEqual(
            portable_path(PROJECT_ROOT / "qa_models/data/qa_final/train.json"),
            "qa_models/data/qa_final/train.json",
        )
        # Binary F1-R: fn missed (FN=1), empty+good caught (TP=2), clean flagged (FP=1) -> P=2/3, R=2/3, F1=2/3
        metrics = self.cascade()
        self.assertAlmostEqual(metrics["f1_r"], 2 / 3)
        self.assertIn("layer1_macro_f1", metrics)
        self.assertIn("layer2_span_iou_f1", metrics)
        # Partial-credit syllable F1-S_p: gold="một hai ba" (3 syllables), pred="một hai" (2 syllables)
        # R_S = 2/3, P_S = 2/2 = 1.0 -> F1-S_p = 0.8 (plus 1 clean FP span -> P_S = 1/2 = 0.5)
        e_err = Example("e1", "ctx", "q", "một hai ba bốn", "intrinsic_hallucination",
                        metadata={"span_label": [{"span": "một hai ba"}]})
        e_clean = Example("e2", "ctx", "q", "đúng rồi", "no_hallucination",
                          metadata={"span_label": []})
        p_err = Layer2Prediction("e1", ("một hai",), ())
        p_clean = Layer2Prediction("e2", ("đúng",), ())
        scores = _span_partial_credit_f1([e_err, e_clean], [p_err, p_clean])
        self.assertAlmostEqual(scores["recall"], 2 / 3)
        self.assertAlmostEqual(scores["precision"], 0.5)
        self.assertAlmostEqual(scores["f1"], 2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
        gate = _binary_response_f1([e_err, e_clean], [Prediction("e1", "extrinsic_hallucination"),
                                                      Prediction("e2", "no_hallucination")])
        self.assertEqual(gate["f1"], 1.0)

    def test_ablation_paths_config_overrides_data_and_output_root_for_colab(self):
        from qa_models.src.ablation import (
            PROJECT_ROOT, apply_paths_to_config, load_ablation_paths,
        )

        # Verify default shipped config loads cleanly
        default_paths = load_ablation_paths(PROJECT_ROOT / "qa_models/configs/ablation_paths.toml")
        self.assertEqual(default_paths.data_dir, (PROJECT_ROOT / "qa_models/data/qa_final").resolve())
        self.assertEqual(default_paths.output_root, (PROJECT_ROOT / "qa_models/outputs").resolve())

        # Verify custom Colab/Drive overrides and artifacts/ normalization
        custom_data = self.root / "drive_data"
        custom_out = self.root / "drive_outputs"
        custom_l1 = self.root / "kaggle_input/l1_run/artifacts"
        custom_paths_file = self.root / "colab_paths.toml"
        custom_paths_file.write_text(toml_text({
            "paths": {
                "data_dir": str(custom_data),
                "output_root": str(custom_out),
                "ablation_config_dir": str(self.root / "ablation_cfgs"),
                "report_dir": str(self.root / "drive_reports"),
            },
            "models": {
                "layer1_config": "qa_models/configs/layer1/mmbert_base.toml",
                "layer2_config": "qa_models/configs/layer2/mmbert_base.toml",
                "layer3_configs": ["qa_models/configs/layer3/mmbert_base.toml"],
                "layer4_config": "qa_models/configs/layer4/vit5_base.toml",
            },
            "pretrained_outputs": {
                "layer1": str(custom_l1),
            },
        }), encoding="utf-8")
        paths = load_ablation_paths(custom_paths_file)
        l4_cfg = load_config(PROJECT_ROOT / "qa_models/configs/layer4/vit5_base.toml")
        rebased = apply_paths_to_config(l4_cfg, paths)
        self.assertEqual(rebased.data.train_path, custom_data / "train.json")
        self.assertEqual(rebased.training.output_dir, (custom_out / "layer4/vit5_base").resolve())

        l1_cfg = load_config(PROJECT_ROOT / "qa_models/configs/layer1/mmbert_base.toml")
        rebased_l1 = apply_paths_to_config(l1_cfg, paths, pretrained_key="layer1")
        self.assertEqual(rebased_l1.training.output_dir, custom_l1.parent.resolve())

    def test_select_best_model_configs_picks_highest_trainable_scores(self):
        from qa_models.src.ablation import PROJECT_ROOT, select_best_model_configs

        best = select_best_model_configs(PROJECT_ROOT / "qa_models/outputs")
        self.assertEqual(best["layer1"]["config"].name, "viclsr.toml")
        self.assertEqual(best["layer2"]["config"].name, "xlmr_large.toml")
        self.assertEqual(best["layer3"]["config"].name, "xlmr_large.toml")
        self.assertEqual(best["layer4"]["config"].name, "mt5_base.toml")


if __name__ == "__main__":
    unittest.main()
