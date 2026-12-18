"""Zero/few-shot generation for Layer-4 action planning and answer repair."""

from __future__ import annotations

import json
import random

import torch

from qa_models.prompts.layer4_repair import PROMPT_VERSION, build_messages, user_prompt
from qa_models.src.data import load_examples
from qa_models.tasks.layer1.generative_adapter import MultimodalZeroShotLayer1Adapter
from qa_models.tasks.layer4.labels import REPAIR_ACTIONS
from qa_models.tasks.layer4.records import Repair, RepairPrediction, repair_examples


_REFUSAL_PHRASES = (
    "không thể trả lời",
    "không đủ thông tin",
    "không thể xác định",
    "không được đề cập",
    "ngữ cảnh không",
)


def _is_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in _REFUSAL_PHRASES)


def _invalid(example_id: str, output: str, message: str) -> RepairPrediction:
    return RepairPrediction(example_id, None, None, output, True, message)


def parse_repair_output(output: str, example) -> RepairPrediction:
    """Parse the first schema-valid JSON object; never copy the source on failure."""
    decoder = json.JSONDecoder()
    expected_keys = {"repairs", "fixed_answer"} if example.requires_actions else {"fixed_answer"}
    last_error = "no JSON object found"
    for index, character in enumerate(output):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(output[index:])
        except json.JSONDecodeError as error:
            last_error = str(error)
            continue
        if not isinstance(payload, dict) or set(payload) != expected_keys:
            last_error = f"expected exactly keys {sorted(expected_keys)}"
            continue
        fixed = payload.get("fixed_answer")
        if not isinstance(fixed, str) or not fixed.strip():
            last_error = "fixed_answer must be a non-empty string"
            continue
        if not example.requires_actions:
            return RepairPrediction(example.example_id, None, fixed.strip(), output)
        rows = payload.get("repairs")
        if not isinstance(rows, list):
            last_error = "repairs must be a list"
            continue
        repairs: list[Repair] = []
        valid = True
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"span_id", "repair_action"}:
                last_error = "every repair must contain exactly span_id and repair_action"
                valid = False
                break
            span_id, action = row["span_id"], row["repair_action"]
            if type(span_id) is not int or action not in REPAIR_ACTIONS:
                last_error = "invalid span_id or repair_action"
                valid = False
                break
            repairs.append(Repair(span_id, action))
        actual = [repair.span_id for repair in repairs]
        expected = [error.span_id for error in example.errors]
        if not valid or len(actual) != len(set(actual)) or set(actual) != set(expected):
            last_error = "repair span_ids must be unique and exactly match input errors"
            continue
        repairs.sort(key=lambda repair: repair.span_id)
        return RepairPrediction(example.example_id, tuple(repairs), fixed.strip(), output)
    return _invalid(example.example_id, output, last_error)


class GenerativeLayer4Adapter(MultimodalZeroShotLayer1Adapter):
    task_name = "layer4"
    task_display = "Layer-4"
    labels = REPAIR_ACTIONS
    prompt_version = PROMPT_VERSION
    prompt_builder = staticmethod(build_messages)
    user_prompt_builder = staticmethod(user_prompt)
    parse_prediction = staticmethod(parse_repair_output)

    def __init__(self, config) -> None:
        super().__init__(config)
        self.demonstrations = None

    def chat_template_kwargs(self) -> dict:
        params = self.config.model.params
        return ({"enable_thinking": bool(params["enable_thinking"])}
                if "enable_thinking" in params else {})

    def build_prompt_messages(self, example):
        return self.prompt_builder(example, self._get_demonstrations())

    def _encode_prompts(self, examples, *, padding=False, return_tensors=None):
        if self.processor is None:
            raise RuntimeError("Processor has not been loaded")
        prompts = [self._format_prompt(example) for example in examples]
        encoded = self.processor(
            text=prompts, padding=padding, truncation=False,
            add_special_tokens=False, return_tensors=return_tensors,
        )
        limit = int(self.config.model.params.get(
            "max_input_length", self.config.training.max_length
        ))
        for example, mask in zip(examples, encoded["attention_mask"], strict=True):
            length = int(sum(mask))
            if length > limit:
                raise ValueError(
                    f"{example.example_id}: Layer-4 prompt has {length} tokens, "
                    f"exceeds max_input_length={limit}; input is never silently truncated"
                )
        return encoded

    @property
    def input_mode(self) -> str:
        return str(self.config.model.params.get("input_mode", "span_only"))

    @property
    def output_schema_name(self) -> str:
        return (
            "fixed_answer"
            if self.input_mode in {"direct", "full_guided_no_action"}
            else "repairs+fixed_answer"
        )

    def _get_demonstrations(self):
        if self.config.model.method != "few_shot":
            return []
        if self.demonstrations is None:
            train = repair_examples(
                load_examples(self.config.data.train_path, self.config.data), input_mode=self.input_mode
            )
            pinned_ids = self.config.model.params.get("demonstration_ids")
            if pinned_ids:
                by_id = {example.example_id: example for example in train}
                missing = [item for item in pinned_ids if item not in by_id]
                if missing:
                    raise ValueError(f"Configured demonstration_ids not found in TRAIN: {missing}")
                if len(set(pinned_ids)) != len(pinned_ids):
                    raise ValueError("Configured demonstration_ids must be unique")
                self.demonstrations = [by_id[item] for item in pinned_ids]
            else:
                self.demonstrations = self.select_demonstrations(
                    train, shots_per_label=int(self.config.model.params.get("shots_per_label", 1)),
                    seed=self.config.training.seed,
                )
        return self.demonstrations

    @classmethod
    def select_demonstrations(cls, train_examples, *, shots_per_label: int, seed: int):
        if shots_per_label < 1:
            raise ValueError("shots_per_label must be positive")
        rng = random.Random(seed)
        selected = []
        used_ids = set()
        for label in REPAIR_ACTIONS:
            candidates = [
                example for example in train_examples
                if example.example_id not in used_ids
                and any(repair.repair_action == label for repair in example.gold_repairs)
            ]
            if len(candidates) < shots_per_label:
                raise ValueError(f"Not enough TRAIN demonstrations for repair action {label!r}")
            # Prefer clean single-span non-refusal examples for minimal-edit actions so
            # short unanswerable refusals do not bias 4-shot ICL behavior.
            preferred = [
                example for example in candidates
                if len(example.errors) == 1
                and (label == "rewrite_claim" or not _is_refusal(example.fixed_answer))
            ]
            pool = preferred if len(preferred) >= shots_per_label else candidates
            pool.sort(key=lambda example: (len(user_prompt(example)), example.example_id))
            # Pick from the middle-short band (25th-50th percentile) when pool is large,
            # avoiding both extreme short edge cases and overly long prompts.
            if len(pool) >= max(8, shots_per_label * 4):
                lo = len(pool) // 4
                hi = max(lo + shots_per_label, len(pool) // 2)
                pool = pool[lo:hi]
            rng.shuffle(pool)
            chosen = pool[:shots_per_label]
            selected.extend(chosen)
            used_ids.update(example.example_id for example in chosen)
        return selected

    def _predict_batch(self, examples):
        if self.processor is None or self.model is None:
            raise RuntimeError("Model and processor have not been loaded")
        inputs = self._encode_prompts(examples, padding=True, return_tensors="pt").to(self.model.device)
        width = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=int(self.config.model.params.get("max_new_tokens", 512)),
                do_sample=False,
                use_cache=True,
            )
        decoded = self.processor.batch_decode(generated[:, width:], skip_special_tokens=True)
        return [parse_repair_output(text, example)
                for example, text in zip(examples, decoded, strict=True)]

    def save(self, output_dir):
        # Reuse the model-loading behavior but publish the correct response contract.
        from qa_models.utils.io import write_json
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "adapter_metadata.json", {
            "task": self.task_name,
            "checkpoint": self.config.model.checkpoint,
            "method": self.config.model.method,
            "prompt_version": self.prompt_version,
            "input_mode": self.input_mode,
            "output_schema": self.output_schema_name,
            "seed": self.config.training.seed,
            "decoding": {
                "do_sample": False,
                "max_input_length": int(self.config.model.params.get(
                    "max_input_length", self.config.training.max_length
                )),
                "max_new_tokens": int(self.config.model.params.get("max_new_tokens", 512)),
                **self.chat_template_kwargs(),
            },
            "demonstration_ids": [x.example_id for x in self._get_demonstrations()],
        })
