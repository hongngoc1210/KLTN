"""Layer-4 response repair contracts and offline tests."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from qa_models.prompts.layer4_repair import SYSTEM_PROMPT, target_json, user_prompt
from qa_models.src.config_loader import load_config
from qa_models.src.pipeline import run_experiment
from qa_models.tasks.layer4.generative_adapter import parse_repair_output
from qa_models.tasks.layer4.metrics import repair_metrics, validation_metrics
from qa_models.tasks.layer4.no_edit_adapter import NoEditLayer4Adapter
from qa_models.tasks.layer4.records import RepairPrediction, repair_examples
from qa_models.tests.test_layer3 import source

ROOT = Path(__file__).resolve().parents[1]


def config(stem="qwen35_4b_zero_shot"):
    return load_config(ROOT / "configs/layer4" / f"{stem}.toml")


def response(input_mode="span_only"):
    item = source()
    item = replace(item, metadata={
        **item.metadata,
        "fixed_answer": "Đà Nẵng là địa điểm được nhắc đến.",
    })
    return repair_examples([item], input_mode=input_mode)[0]


class Layer4RepairContractTests(unittest.TestCase):
    def test_standalone_model_roster_matches_the_eight_planned_configurations(self):
        configs = [load_config(path) for path in sorted((ROOT / "configs/layer4").glob("*.toml"))]
        roster = {(item.model.checkpoint, item.model.method) for item in configs}
        self.assertEqual(len(configs), 8)
        self.assertEqual(roster, {
            ("none", "no_edit"),
            ("VietAI/vit5-base", "full_finetuning"),
            ("google/mt5-base", "full_finetuning"),
            ("Qwen/Qwen3.5-4B", "zero_shot"),
            ("Qwen/Qwen3.5-4B", "few_shot"),
            ("Qwen/Qwen3.5-4B", "qlora"),
            ("google/gemma-4-E4B-it", "zero_shot"),
            ("google/gemma-4-E4B-it", "few_shot"),
        })

    def test_no_edit_baseline_copies_answer_without_predicting_actions(self):
        x = response()
        prediction = NoEditLayer4Adapter(config("no_edit")).predict([x])[0]
        self.assertEqual(prediction.fixed_answer, x.answer)
        self.assertIsNone(prediction.repairs)
        self.assertFalse(prediction.parse_error)

    def test_response_projection_groups_spans_and_does_not_leak_labels(self):
        x = response()
        self.assertEqual(x.example_id, source().example_id)
        self.assertEqual(len(x.errors), 1)
        payload = x.input_payload()
        self.assertEqual(set(payload), {"content", "question", "answer", "errors"})
        self.assertEqual(set(payload["errors"][0]), {"span_id", "span"})
        serialized = json.dumps(payload, ensure_ascii=False)
        for forbidden in ("repair_action", "fixed_answer", "question_type", '"label"'):
            self.assertNotIn(forbidden, serialized)

    def test_input_modes_expose_only_the_planned_fields(self):
        expected = {
            "direct": None,
            "span_only": {"span_id", "span"},
            "span_evidence": {"span_id", "span", "evidence"},
            "full_guided": {"span_id", "span", "evidence", "diagnosis"},
            "full_guided_no_action": {"span_id", "span", "evidence", "diagnosis"},
        }
        for mode, fields in expected.items():
            with self.subTest(mode=mode):
                x = response(mode)
                payload = x.input_payload()
                if fields is None:
                    self.assertNotIn("errors", payload)
                else:
                    self.assertEqual(set(payload["errors"][0]), fields)

    def test_target_and_parser_return_actions_plus_fixed_answer(self):
        x = response()
        parsed = parse_repair_output(target_json(x), x)
        self.assertFalse(parsed.parse_error)
        self.assertEqual(parsed.fixed_answer, x.fixed_answer)
        self.assertEqual(parsed.repairs, x.gold_repairs)
        self.assertIn('"fixed_answer"', user_prompt(x))
        self.assertIn("TOÀN BỘ câu trả lời", SYSTEM_PROMPT)

    def test_direct_mode_emits_only_fixed_answer(self):
        x = response("direct")
        self.assertEqual(set(json.loads(target_json(x))), {"fixed_answer"})
        parsed = parse_repair_output(target_json(x), x)
        self.assertIsNone(parsed.repairs)
        self.assertFalse(parsed.parse_error)

    def test_parser_rejects_missing_duplicate_or_unknown_span_ids(self):
        x = response()
        invalid = (
            '{"repairs":[],"fixed_answer":"ok"}',
            '{"repairs":[{"span_id":0,"repair_action":"other"}],"fixed_answer":"ok"}',
            '{"repairs":[{"span_id":0,"repair_action":"replace_span"},'
            '{"span_id":0,"repair_action":"replace_span"}],"fixed_answer":"ok"}',
            '{"repairs":[{"span_id":0,"repair_action":"replace_span"}],"fixed_answer":""}',
        )
        for raw in invalid:
            with self.subTest(raw=raw):
                prediction = parse_repair_output(raw, x)
                self.assertTrue(prediction.parse_error)
                self.assertIsNone(prediction.fixed_answer)

    def test_repeated_sum_style_spans_keep_distinct_local_ids(self):
        base = source()
        annotations = [
            {"span": "Huế", "label": "unsupported", "evidence": None,
             "diagnosis": "other", "repair_action": "replace_span"},
            {"span": "Huế", "label": "unsupported", "evidence": None,
             "diagnosis": "other", "repair_action": "replace_span"},
        ]
        item = replace(base, metadata={"span_label": annotations,
                                      "fixed_answer": "Đà Nẵng là địa điểm đúng."})
        projected = repair_examples([item], input_mode="full_guided")[0]
        self.assertEqual([error.span_id for error in projected.errors], [0, 1])
        schema = user_prompt(projected)
        self.assertIn('"span_id":0', schema)
        self.assertIn('"span_id":1', schema)
        parsed = parse_repair_output(target_json(projected), projected)
        self.assertFalse(parsed.parse_error)
        self.assertEqual(len(parsed.repairs), 2)

    def test_gold_prediction_scores_one_and_parse_failure_scores_zero(self):
        x = response()
        gold = parse_repair_output(target_json(x), x)
        scores = repair_metrics([x], [gold])
        self.assertEqual(scores["correction_accuracy_error"], 1.0)
        self.assertEqual(scores["edit"]["f0_5"], 1.0)
        self.assertEqual(scores["edit_error"]["f0_5"], 1.0)
        self.assertEqual(scores["edit_all"]["f0_5"], 1.0)
        self.assertEqual(scores["sari_error"]["sari"], 1.0)
        self.assertEqual(scores["action"]["accuracy"], 1.0)
        self.assertEqual(len(scores["action"]["confusion_matrix"]["matrix"]), 4)
        bad = RepairPrediction(x.example_id, None, None, "bad", True, "bad JSON")
        scores = repair_metrics([x], [bad])
        self.assertEqual(scores["correction_accuracy_error"], 0.0)
        self.assertEqual(scores["edit"]["f0_5"], 0.0)
        self.assertEqual(scores["parse_error_rate"], 1.0)

    def test_validation_edit_f05_uses_error_subset_for_gold_span_and_all_for_direct(self):
        err_item = replace(source(), metadata={
            **source().metadata,
            "fixed_answer": "Đà Nẵng là địa điểm được nhắc đến.",
        })
        clean_item = replace(
            source(),
            example_id="clean_1",
            label="no_hallucination",
            answer="Đà Nẵng nằm ở miền Trung.",
            metadata={"span_label": []},
        )
        for mode in ("span_only", "direct"):
            examples = repair_examples([err_item, clean_item], input_mode=mode)
            preds = [
                parse_repair_output(target_json(examples[0]), examples[0]),
                RepairPrediction(examples[1].example_id, None, None, "bad", True, "parse error"),
            ]
            val = validation_metrics(examples, preds)
            self.assertEqual(val["edit_f0_5_error"], 1.0)
            self.assertLess(val["edit_f0_5_all"], 1.0)
            if mode == "span_only":
                self.assertEqual(val["edit_f0_5"], val["edit_f0_5_error"])
            else:
                self.assertEqual(val["edit_f0_5"], val["edit_f0_5_all"])

    def test_seq2seq_configs_have_lr_warmup_fp32_and_512_target_limit(self):
        for stem in ("vit5_base", "mt5_base"):
            cfg = config(stem)
            self.assertGreater(float(cfg.training.params.get("warmup_ratio", 0.0)), 0.0)
            self.assertFalse(bool(cfg.training.params.get("fp16", False)))
            self.assertGreaterEqual(int(cfg.model.params.get("max_target_length", 0)), 512)
            self.assertGreaterEqual(int(cfg.training.params.get("min_epochs", 0)), 1)

    def test_few_shot_configs_pin_identical_four_demonstration_ids(self):
        qwen_ids = config("qwen35_4b_few_shot").model.params.get("demonstration_ids")
        gemma_ids = config("gemma4_e4b_few_shot").model.params.get("demonstration_ids")
        self.assertEqual(qwen_ids, gemma_ids)
        self.assertEqual(len(qwen_ids), 4)
        self.assertEqual(len(set(qwen_ids)), 4)

    def test_seq2seq_adapters_are_independent_of_layer2_and_handle_ragged_decode(self):
        from qa_models.models.mt5_base_layer4 import MT5BaseLayer4Adapter
        from qa_models.models.vit5_base_layer4 import ViT5BaseLayer4Adapter
        from qa_models.tasks.layer4.seq2seq_adapter import Seq2SeqLayer4Adapter

        self.assertTrue(issubclass(MT5BaseLayer4Adapter, Seq2SeqLayer4Adapter))
        self.assertTrue(issubclass(ViT5BaseLayer4Adapter, Seq2SeqLayer4Adapter))
        for cls in (Seq2SeqLayer4Adapter, MT5BaseLayer4Adapter, ViT5BaseLayer4Adapter):
            for base in cls.__mro__:
                self.assertNotIn("tasks.layer2.vit5_adapter", base.__module__)

        mt5 = MT5BaseLayer4Adapter(config("mt5_base"))
        self.assertEqual(mt5._warmup_steps(12012), 376)
        src = mt5._source(response("span_only"))
        self.assertIn("OUTPUT_SCHEMA:", src)
        self.assertLess(src.index('"errors":'), src.index('"content":'))

        class _DummyTokenizer:
            pad_token_id = 0

            def batch_decode(self, ids, **kwargs):
                return [",".join(map(str, row)) for row in ids]

        mt5.tokenizer = _DummyTokenizer()
        self.assertEqual(mt5._decode_token_ids([[1, 2, -100], [3, 4, 5, 6]]), ["1,2,0", "3,4,5,6"])

    def test_seq2seq_dataset_allows_sentencepiece_whitespace_and_nfkc_normalization(self):
        import re
        import unicodedata
        from qa_models.models.mt5_base_layer4 import MT5BaseLayer4Adapter
        from qa_models.tasks.layer4.seq2seq_adapter import Dataset as _Ds

        item = replace(source(), metadata={
            **source().metadata,
            "fixed_answer": "Cường độ 2 s⁻¹.  \n- Kết quả đạt chuẩn…",
        })
        ex = repair_examples([item], input_mode="span_only")[0]

        class _SentencePieceLikeTokenizer:
            pad_token_id = 0
            unk_token_id = 2

            def __init__(self):
                self._texts = []

            def __call__(self, texts=None, *, text_target=None, **kwargs):
                batch = text_target if text_target is not None else texts
                ids = []
                for text in batch:
                    # Simulate SentencePiece collapsing repeated spaces & NFKC
                    norm = unicodedata.normalize("NFKC", re.sub(r" {2,}", " ", text))
                    idx = len(self._texts)
                    self._texts.append(norm)
                    ids.append([idx + 10])
                return {"input_ids": ids, "attention_mask": [[1] for _ in ids]}

            def batch_decode(self, id_rows, **kwargs):
                return [self._texts[row[0] - 10] for row in id_rows]

        mt5 = MT5BaseLayer4Adapter(config("mt5_base"))
        mt5.tokenizer = _SentencePieceLikeTokenizer()
        with patch.object(_Ds, "from_list", side_effect=lambda rows: rows, create=True):
            rows = mt5._dataset([ex], with_labels=True)
        self.assertEqual(len(rows), 1)

        # Broken JSON structure must still be rejected.
        class _CorruptTokenizer(_SentencePieceLikeTokenizer):
            def batch_decode(self, id_rows, **kwargs):
                return ["not valid json" for _ in id_rows]

        mt5.tokenizer = _CorruptTokenizer()
        with patch.object(_Ds, "from_list", side_effect=lambda rows: rows, create=True):
            with self.assertRaises(ValueError):
                mt5._dataset([ex], with_labels=True)

    def test_seq2seq_preserves_visible_unk_for_oov_tokens(self):
        from qa_models.models.mt5_base_layer4 import MT5BaseLayer4Adapter
        from qa_models.tasks.layer4.seq2seq_adapter import Dataset as _Ds

        mt5 = MT5BaseLayer4Adapter(config("mt5_base"))

        class _UnkTokenizer:
            pad_token_id = 0
            eos_token_id = 1
            unk_token_id = 2
            unk_token = "<unk>"
            all_special_ids = [0, 1, 2]

            def __call__(self, texts=None, *, text_target=None, **kwargs):
                batch = text_target if text_target is not None else texts
                # Simulate an OOV token mapped to unk_token_id=2 inside valid JSON
                return {"input_ids": [[10, 2, 1] for _ in batch],
                        "attention_mask": [[1, 1, 1] for _ in batch]}

            def batch_decode(self, id_rows, *, skip_special_tokens=False, **kwargs):
                assert skip_special_tokens is False
                # Verify pad/eos removed while unk_token_id=2 kept
                for row in id_rows:
                    assert 0 not in row and 1 not in row and 2 in row
                return [
                    '{"repairs":[{"span_id":0,"repair_action":"replace_span"}],"fixed_answer":"Đà Nẵng <unk>"}'
                    for _ in id_rows
                ]

        mt5.tokenizer = _UnkTokenizer()
        decoded = mt5._decode_token_ids([[0, 10, 2, 1, -100]])
        self.assertIn("<unk>", decoded[0])
        ex = response("span_only")
        with patch.object(_Ds, "from_list", side_effect=lambda rows: rows, create=True):
            rows = mt5._dataset([ex], with_labels=True)
        self.assertEqual(len(rows), 1)


class Layer4PipelineTests(unittest.TestCase):
    def test_pipeline_writes_response_level_predictions(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            x = source()
            row = {"qa_id": x.example_id, "content": x.context, "question": x.question,
                   "answer": x.answer, "label": x.label, **x.metadata,
                   "fixed_answer": "Đà Nẵng là địa điểm được nhắc đến."}
            path = root / "test.json"
            path.write_text(json.dumps([row], ensure_ascii=False), encoding="utf-8")
            cfg = config("gemma4_e4b_zero_shot")
            cfg = replace(cfg, data=replace(cfg.data, test_path=path),
                          training=replace(cfg.training, output_dir=root))
            example = repair_examples([x if "fixed_answer" in x.metadata else
                replace(x, metadata={**x.metadata, "fixed_answer": row["fixed_answer"]})])[0]
            prediction = parse_repair_output(target_json(example), example)
            adapter = Mock()
            adapter.predict.return_value = [prediction]
            with patch("qa_models.src.layer4_pipeline.load_adapter_class",
                       return_value=Mock(return_value=adapter)):
                result = run_experiment(cfg, "evaluate")
            adapter.save.assert_called_once_with(root / "artifacts")
            self.assertTrue(result["metrics"]["generates_repaired_answer"])
            self.assertNotIn("changed_detection", result["metrics"])
            self.assertTrue(result["metrics"]["clean_subset_is_oracle_sanity_only"])
            saved = json.loads((root / "predictions.json").read_text(encoding="utf-8"))[0]
            self.assertEqual(saved["fixed_answer"], row["fixed_answer"])
            self.assertIn("repairs", saved)
            self.assertEqual(saved["source_example_id"], x.example_id)
            self.assertEqual(saved["input_errors"][0]["span_id"], 0)
            self.assertEqual(saved["span_mapping"][0]["span_index"], 0)


if __name__ == "__main__":
    unittest.main()
