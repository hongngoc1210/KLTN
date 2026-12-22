"""Statistical-contract checks; no trained model or GPU is needed."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

from qa_models.scripts.paired_bootstrap import compare_files
from qa_models.src.ablation import toml_text
from qa_models.src.bootstrap import (
    METRICS, bootstrap_comparisons, holm_bonferroni, read_repair_predictions,
    sample_statistics, scores_from_statistics,
)
from qa_models.tasks.layer4.metrics import repair_metrics
from qa_models.tasks.layer4.records import RepairError, RepairExample, RepairPrediction
from qa_models.utils.io import write_json


class BootstrapChecks(unittest.TestCase):
    def setUp(self):
        # Two correlated QA responses in doc A, and unequal cluster sizes.
        self.examples = [self.example("a1", "A"), self.example("a2", "A"),
                         self.example("b1", "B"), self.example("c1", "C", clean=True)]
        self.copy = [RepairPrediction(row.example_id, None, row.answer) for row in self.examples]
        self.oracle = [RepairPrediction(row.example_id, None, row.fixed_answer) for row in self.examples]

    @staticmethod
    def example(identifier, doc, clean=False):
        return RepairExample(identifier, "Đúng", "?", "Đúng" if clean else "Sai",
                             () if clean else (RepairError(0, "Sai", (0, 3)),), (), "Đúng",
                             input_mode="direct", metadata={"doc_id": doc})

    def test_sufficient_statistics_agree_with_existing_corpus_metrics(self):
        predictions = [self.oracle[0], self.copy[1],
                       RepairPrediction("b1", None, None, parse_error=True),
                       RepairPrediction("c1", None, None, parse_error=True)]
        for subset in ("all", "error", "clean"):
            pairs = [(example, prediction) for example, prediction in zip(self.examples, predictions)
                     if subset == "all" or example.is_error == (subset == "error")]
            expected = repair_metrics([pair[0] for pair in pairs], [pair[1] for pair in pairs])
            stats = np.sum([sample_statistics(*pair) for pair in pairs], axis=0)
            scores = dict(zip(METRICS, scores_from_statistics(stats, METRICS), strict=True))
            self.assertAlmostEqual(scores["edit_f0_5"], expected["edit_all"]["f0_5"])
            self.assertAlmostEqual(scores["correction_accuracy"], expected["correction_accuracy"])
            self.assertAlmostEqual(scores["changed_f1"], expected["changed_detection"]["changed_f1"])
            self.assertAlmostEqual(scores["unchanged_f1"], expected["changed_detection"]["unchanged_f1"])
            if subset == "error":
                self.assertAlmostEqual(scores["sari"], expected["sari_error"]["sari"])
                self.assertAlmostEqual(scores["preservation"], expected["preservation_error"])
            elif subset == "clean":
                self.assertEqual(scores["preservation"], expected["preservation_clean"])

    def test_identical_runs_have_zero_delta_and_p_one(self):
        result = bootstrap_comparisons(self.examples, {"base": self.copy, "same": self.copy},
                                       baseline="base", n_resamples=200)
        for row in result["comparisons"]:
            self.assertEqual((row["delta"], row["ci_low"], row["ci_high"]), (0, 0, 0))
            self.assertEqual(row["p_value_holm"], 1)
            self.assertFalse(row["significant_holm"])

    def test_documents_are_sampled_as_whole_clusters_with_corpus_reweighting(self):
        # Candidate correct only on the two responses of doc A. Response-level
        # sampling would have a different distribution and is deliberately not used.
        candidate = [self.oracle[0], self.oracle[1], self.copy[2], self.copy[3]]
        seed, count = 19, 200
        result = bootstrap_comparisons(self.examples, {"base": self.copy, "new": candidate},
                                       baseline="base", metrics=("correction_accuracy",),
                                       n_resamples=count, seed=seed)
        # Independent enumerated statistic from multinomial document draws.
        draws = np.random.default_rng(seed).multinomial(3, [1 / 3] * 3, size=count)
        difference = 2 * draws[:, 0] / (2 * draws[:, 0] + draws[:, 1] + draws[:, 2])
        row = result["comparisons"][0]
        self.assertEqual(result["num_documents"], 3)
        self.assertEqual(row["delta"], .5)
        np.testing.assert_allclose([row["ci_low"], row["ci_high"]], np.quantile(difference, [.025, .975]))
        self.assertAlmostEqual(row["bootstrap_standard_error"], difference.std(ddof=1))
        expected_p = (1 + np.count_nonzero(np.abs(difference - .5) >= .5 - 1e-12)) / (count + 1)
        self.assertAlmostEqual(row["p_value"], expected_p)

    def test_swapping_models_reverses_delta_and_ci_but_not_two_sided_p(self):
        first = bootstrap_comparisons(self.examples, {"a": self.copy, "b": self.oracle},
                                      baseline="a", n_resamples=200)
        second = bootstrap_comparisons(self.examples, {"a": self.copy, "b": self.oracle},
                                       baseline="b", n_resamples=200)
        for forward, reverse in zip(first["comparisons"], second["comparisons"], strict=True):
            self.assertAlmostEqual(forward["delta"], -reverse["delta"])
            self.assertAlmostEqual(forward["ci_low"], -reverse["ci_high"])
            self.assertAlmostEqual(forward["ci_high"], -reverse["ci_low"])
            self.assertEqual(forward["p_value"], reverse["p_value"])

    def test_holm_step_down_and_full_family_scope(self):
        np.testing.assert_allclose(holm_bonferroni([.03, .01, .04]), [.06, .03, .06])
        result = bootstrap_comparisons(self.examples,
                                       {"a": self.copy, "b": self.copy, "c": self.oracle},
                                       baseline="a", n_resamples=100)
        self.assertEqual(result["family_size"], 4)
        for row in result["comparisons"]:
            self.assertGreaterEqual(row["p_value_holm"], row["p_value"])

    def test_subset_is_selected_from_gold_and_rejects_too_few_clusters(self):
        result = bootstrap_comparisons(self.examples, {"a": self.copy, "b": self.oracle},
                                       baseline="a", subset="error", n_resamples=100)
        self.assertEqual(result["num_examples"], 3)
        self.assertEqual(result["num_documents"], 2)
        with self.assertRaisesRegex(ValueError, "at least two"):
            bootstrap_comparisons(self.examples, {"a": self.copy, "b": self.oracle},
                                  baseline="a", subset="clean", n_resamples=100)

    def test_prediction_loader_reorders_but_rejects_missing_duplicate_and_mismatched_gold(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.json"
            rows = [asdict(row) for row in self.oracle]
            write_json(path, list(reversed(rows)))
            self.assertEqual(read_repair_predictions(path, self.examples), self.oracle)
            for malformed, message in ((rows[:-1], "missing 1"),
                                       ([*rows, rows[0]], "duplicate"),
                                       ([{**rows[0], "gold_fixed_answer": "wrong"}, *rows[1:]], "frozen gold")):
                write_json(path, malformed)
                with self.assertRaisesRegex(ValueError, message):
                    read_repair_predictions(path, self.examples)

    def test_file_workflow_writes_reports_with_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gold_rows = [{"qa_id": example.example_id, "doc_id": example.metadata["doc_id"],
                          "content": example.context, "question": example.question, "answer": example.answer,
                          "label": "intrinsic_hallucination" if example.is_error else "no_hallucination",
                          "fixed_answer": example.fixed_answer,
                          "span_label": [{"span": "Sai", "diagnosis": "entity_substitution",
                                          "repair_action": "replace_span"}] if example.is_error else []}
                         for example in self.examples]
            write_json(root / "test.json", gold_rows)
            raw = {"data": {field: str(root / "test.json")
                            for field in ("train_path", "validation_path", "test_path")},
                   "model": {"name": "unused", "checkpoint": "unused", "adapter": "unused:Unused",
                             "family": "unused", "method": "unused"}}
            (root / "config.toml").write_text(toml_text(raw))
            write_json(root / "baseline.json", [asdict(row) for row in self.copy])
            write_json(root / "candidate.json", [asdict(row) for row in self.oracle])
            report = compare_files(config_path=root / "config.toml", baseline_path=root / "baseline.json",
                                   candidates={"oracle": root / "candidate.json"},
                                   output_dir=root / "report", n_resamples=200)
            self.assertEqual(report["provenance"]["gold_data"]["split"], "test")
            for suffix in ("json", "csv", "md"):
                self.assertTrue((root / f"report/paired_bootstrap.{suffix}").is_file())
            saved = json.loads((root / "report/paired_bootstrap.json").read_text())
            self.assertEqual(saved, report)


if __name__ == "__main__":
    unittest.main()
