"""Layer-4 completion-only QLoRA for action planning plus fixed answer."""

from __future__ import annotations

import numpy as np

from qa_models.models.qwen35_4b_qlora import Qwen35QLoRAAdapter
from qa_models.prompts.layer4_repair import PROMPT_VERSION, build_messages, target_json
from qa_models.tasks.layer2.causal_generation_trainer import (
    GenerationCompletionCollator,
    Layer2CausalGenerationTrainer,
)
from qa_models.tasks.layer4.callbacks import MinEpochEarlyStoppingCallback
from qa_models.tasks.layer4.generative_adapter import GenerativeLayer4Adapter, parse_repair_output
from qa_models.tasks.layer4.labels import REPAIR_ACTIONS
from qa_models.tasks.layer4.metrics import validation_metrics


class Qwen35QLoRALayer4Adapter(Qwen35QLoRAAdapter):
    task_name = "layer4"
    task_display = "Layer-4"
    response_field = "repair"
    labels = REPAIR_ACTIONS
    prompt_version = PROMPT_VERSION
    prompt_builder = staticmethod(build_messages)
    target_builder = staticmethod(target_json)
    validation_metric = staticmethod(validation_metrics)
    input_mode = GenerativeLayer4Adapter.input_mode

    def __init__(self, config) -> None:
        super().__init__(config)
        self._metric_examples = None

    def _selection_metric_name(self) -> str:
        return "edit_f0_5"

    def build_prompt_messages(self, example):
        return self.prompt_builder(example)

    _encode_prompts = GenerativeLayer4Adapter._encode_prompts

    @property
    def output_schema_name(self) -> str:
        return (
            "fixed_answer"
            if self.input_mode in {"direct", "full_guided_no_action"}
            else "repairs+fixed_answer"
        )

    def _encode_example(self, example):
        if self.processor is None:
            raise RuntimeError("Processor has not been loaded")
        tokenizer = self.processor.tokenizer
        prompt_ids = self._encode_prompts([example])["input_ids"][0]
        text = self.target_builder(example)
        completion_ids = tokenizer(text + (tokenizer.eos_token or ""), add_special_tokens=False)["input_ids"]
        decoded = tokenizer.decode(completion_ids, skip_special_tokens=True)
        parsed = parse_repair_output(decoded, example)
        expected_repairs = example.gold_repairs if example.requires_actions else None
        if parsed.parse_error or parsed.fixed_answer != example.fixed_answer or parsed.repairs != expected_repairs:
            raise ValueError(f"{example.example_id}: Layer-4 target is lossy under this tokenizer")
        if len(prompt_ids) + len(completion_ids) > self.config.training.max_length:
            raise ValueError(f"{example.example_id}: SFT input exceeds training.max_length")
        return {"input_ids": prompt_ids + completion_ids,
                "attention_mask": [1] * (len(prompt_ids) + len(completion_ids)),
                "labels": [-100] * len(prompt_ids) + completion_ids.copy()}

    def _predict_batch(self, examples):
        return GenerativeLayer4Adapter._predict_batch(self, examples)

    def _prepare_validation_dataset(self, examples):
        dataset = self._prepare_sft_dataset(examples)
        encoded = self._encode_prompts(examples)
        return dataset.add_column("generation_input_ids", encoded["input_ids"])

    def fit(self, train_examples, validation_examples):
        self._metric_examples = tuple(validation_examples)
        super().fit(train_examples, validation_examples)

    def _compute_sft_metrics(self, prediction):
        if self._metric_examples is None or self.processor is None:
            raise RuntimeError("Validation examples and processor must be registered")
        tokenizer = self.processor.tokenizer
        ids = np.asarray(prediction.predictions)
        if ids.ndim != 2 or len(ids) != len(self._metric_examples):
            raise ValueError("Layer-4 validation expects one generated completion per response")
        ids = np.where(ids < 0, tokenizer.pad_token_id, ids)
        decoded = tokenizer.batch_decode(ids, skip_special_tokens=True)
        predictions = [parse_repair_output(text, example)
                       for example, text in zip(self._metric_examples, decoded, strict=True)]
        return self.validation_metric(self._metric_examples, predictions)

    def _create_sft_trainer(self, train_dataset, validation_dataset, callbacks):
        from transformers import EarlyStoppingCallback
        converted = []
        for callback in callbacks:
            if isinstance(callback, EarlyStoppingCallback):
                converted.append(MinEpochEarlyStoppingCallback(
                    min_epochs=int(self.config.training.params.get("min_epochs", 0)),
                    patience=callback.early_stopping_patience,
                    threshold=callback.early_stopping_threshold,
                ))
            else:
                converted.append(callback)
        if self.processor is None:
            raise RuntimeError("Processor has not been loaded")
        tokenizer = self.processor.tokenizer
        if tokenizer.pad_token_id is None:
            raise RuntimeError("Tokenizer must define pad_token_id")
        return Layer2CausalGenerationTrainer(
            model=self.model,
            args=self._training_arguments(len(train_dataset)),
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            processing_class=tokenizer,
            data_collator=GenerationCompletionCollator(tokenizer.pad_token_id),
            compute_metrics=self._compute_sft_metrics,
            preprocess_logits_for_metrics=None,
            callbacks=converted,
            generation_kwargs={
                "max_new_tokens": int(self.config.model.params.get("max_new_tokens", 512)),
                "do_sample": False,
                "use_cache": True,
                "pad_token_id": tokenizer.pad_token_id,
                "return_dict_in_generate": False,
                "output_scores": False,
            },
        )

    def save(self, output_dir):
        if self.model is None or self.processor is None or not self._peft_attached:
            raise RuntimeError("Cannot save an untrained Layer-4 QLoRA adapter")
        from qa_models.utils.io import write_json
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.processor.save_pretrained(output_dir)
        write_json(output_dir / "adapter_metadata.json", {
            "task": self.task_name, "base_checkpoint": self.config.model.checkpoint,
            "method": "qlora_sft", "prompt_version": self.prompt_version,
            "input_mode": self.input_mode, "output_schema": self.output_schema_name,
            "selection_metric": "edit_f0_5", "validation_mode": "free_generation_repair",
        })

    def load(self, artifact_dir):
        import json
        metadata = json.loads((artifact_dir / "adapter_metadata.json").read_text(encoding="utf-8"))
        if (
            metadata.get("task") != self.task_name
            or metadata.get("input_mode") != self.input_mode
            or metadata.get("output_schema") != self.output_schema_name
        ):
            raise ValueError("Artifact is not a compatible Layer-4 repair adapter")
        Qwen35QLoRAAdapter.load(self, artifact_dir)
