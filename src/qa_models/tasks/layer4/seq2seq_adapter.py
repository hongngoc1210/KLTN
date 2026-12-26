"""Standalone sequence-to-sequence base adapter for Layer-4 hallucination repair."""

from __future__ import annotations

import json
import logging
import math
import os
import unicodedata
from pathlib import Path
from typing import Sequence

from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)
from transformers.trainer_callback import PrinterCallback
from transformers.trainer_utils import get_last_checkpoint

from qa_models.models.base import BaseModelAdapter
from qa_models.prompts.layer4_repair import SEQ2SEQ_PREFIX, _output_schema, target_json
from qa_models.tasks.layer1.progress import EpochProgressCallback
from qa_models.tasks.layer4.callbacks import MinEpochEarlyStoppingCallback
from qa_models.tasks.layer4.generative_adapter import parse_repair_output
from qa_models.tasks.layer4.metrics import normalize_text, validation_metrics
from qa_models.tasks.layer4.records import RepairExample, RepairPrediction
from qa_models.utils.io import write_json

LOGGER = logging.getLogger("qa_models.layer4.seq2seq")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


class Layer4Seq2SeqCollator(DataCollatorForSeq2Seq):
    """Keep unlabelled prediction batches genuinely label-free."""

    def __call__(self, features, return_tensors=None):
        batch = super().__call__(features, return_tensors=return_tensors)
        if batch.get("labels") is None:
            batch.pop("labels", None)
        return batch


class Seq2SeqLayer4Adapter(BaseModelAdapter):
    """Independent Seq2Seq adapter for response-level Layer-4 repair."""

    task_name = "layer4"
    training_policy = "layer4-standard-json-seq2seq"
    tokenizer_policy = "standard"

    def __init__(self, config) -> None:
        super().__init__(config)
        self.tokenizer = None
        self.model = None
        self.trainer: Seq2SeqTrainer | None = None
        self._metric_examples: list[RepairExample] | None = None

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

    def _hf_token(self) -> str | None:
        name = str(self.config.model.params.get("hf_token_env", "HF_TOKEN"))
        token = os.environ.get(name)
        if bool(self.config.model.params.get("require_hf_token", False)) and not token:
            raise RuntimeError(f"Required Hugging Face token {name!r} is not set")
        return token

    def _load_tokenizer(self, source: str | Path, *, local_files_only: bool = False):
        token = None if local_files_only else self._hf_token()
        kwargs = {"local_files_only": local_files_only}
        if token is not None:
            kwargs["token"] = token
        try:
            return AutoTokenizer.from_pretrained(source, use_fast=True, **kwargs)
        except ValueError as error:
            # Transformers 5.x may misroute SentencePiece spiece.model (e.g. google/mt5-base)
            # into TikToken conversion when use_fast=True. Fall back to the slow SentencePiece
            # tokenizer cleanly.
            LOGGER.warning(
                "Fast tokenizer loading failed for %s (%s); falling back to use_fast=False",
                source, error,
            )
            return AutoTokenizer.from_pretrained(source, use_fast=False, **kwargs)

    def _load_base(self) -> None:
        if self.tokenizer is not None and self.model is not None:
            return
        set_seed(self.config.training.seed)
        token = self._hf_token()
        self.tokenizer = self._load_tokenizer(self.config.model.checkpoint)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config.model.checkpoint,
            token=token,
        )
        self.model.config.layer4_training_policy = self.training_policy

    def _prepare_tokenizer_for_training(self, examples: Sequence[RepairExample]) -> None:
        """Hook for subclasses that extend vocabulary from training text."""
        del examples

    def _model_text(self, text: str) -> str:
        """Hook for lossless text serialization before tokenization."""
        return text

    @staticmethod
    def _source(example: RepairExample) -> str:
        # Place compact task fields (question, answer, errors, output_schema)
        # BEFORE long content so right-truncation never drops answer or errors.
        payload = example.input_payload()
        ordered: dict = {
            "question": payload["question"],
            "answer": payload["answer"],
        }
        if "errors" in payload:
            ordered["errors"] = payload["errors"]
        ordered["content"] = payload["content"]
        return (
            f"{SEQ2SEQ_PREFIX}\n"
            f"OUTPUT_SCHEMA:{json.dumps(_output_schema(example), ensure_ascii=False, separators=(',', ':'))}\n"
            f"INPUT:{json.dumps(ordered, ensure_ascii=False, separators=(',', ':'))}\n"
            "OUTPUT_JSON:"
        )

    @staticmethod
    def _target(example: RepairExample) -> str:
        return target_json(example)

    def _decode_token_ids(self, token_ids) -> list[str]:
        """Decode generated or ragged label IDs while preserving visible <unk> tokens."""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded")
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        all_special_ids = getattr(self.tokenizer, "all_special_ids", None)
        if unk_id is not None and all_special_ids is not None:
            # Keep <unk> visible for OOV tokens while removing structural tokens
            # such as <pad> and </s>.
            removable = set(all_special_ids) - {unk_id}
            safe_ids = [
                [int(index) for index in row if int(index) >= 0 and int(index) not in removable]
                for row in token_ids
            ]
            return self.tokenizer.batch_decode(
                safe_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = 0
        safe_ids = [
            [pad_token_id if int(index) < 0 else int(index) for index in row]
            for row in token_ids
        ]
        return self.tokenizer.batch_decode(
            safe_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def _dataset(self, examples: Sequence[RepairExample], *, with_labels: bool) -> Dataset:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded")
        sources = [self._model_text(self._source(example)) for example in examples]
        untruncated = self.tokenizer(sources, truncation=False, padding=False)["input_ids"]
        source_limit = int(self.config.training.max_length)
        truncated_count = sum(len(ids) > source_limit for ids in untruncated)
        if truncated_count:
            max_seen = max(len(ids) for ids in untruncated)
            LOGGER.warning(
                "Layer-4 Seq2Seq truncated %d/%d source(s) exceeding max_length=%d (max_tokens=%d)",
                truncated_count, len(examples), source_limit, max_seen,
            )

        encoded = self.tokenizer(
            sources,
            truncation=True,
            max_length=source_limit,
            padding=False,
        )
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if unk_id is not None:
            src_unk_examples = sum(
                any(int(index) == unk_id for index in row) for row in encoded["input_ids"]
            )
            if src_unk_examples:
                LOGGER.warning(
                    "Layer-4 Seq2Seq mapped OOV tokens to %s in %d/%d source(s)",
                    getattr(self.tokenizer, "unk_token", None) or "<unk>",
                    src_unk_examples,
                    len(examples),
                )
        labels = None
        if with_labels:
            targets = [self._target(example) for example in examples]
            # Never silently truncate a JSON target or train on a lossy target.
            labels = self.tokenizer(
                text_target=[self._model_text(target) for target in targets],
                truncation=False,
                padding=False,
            )["input_ids"]
            decoded = self._decode_token_ids(labels)
            target_limit = int(self.config.model.params.get("max_target_length", 512))
            whitespace_normalized = 0
            nfkc_normalized = 0
            unk_targets = 0
            unk_sample_ids: list[str] = []
            for example, target, ids, restored in zip(
                examples, targets, labels, decoded, strict=True
            ):
                if len(ids) > target_limit:
                    raise ValueError(
                        f"{example.example_id}: Layer-4 JSON target has {len(ids)} tokens, "
                        f"exceeding max_target_length={target_limit}; increase the limit."
                    )
                parsed = parse_repair_output(restored, example)
                expected_repairs = example.gold_repairs if example.requires_actions else None
                structure_ok = (
                    not parsed.parse_error
                    and parsed.fixed_answer is not None
                    and parsed.repairs == expected_repairs
                )
                if not structure_ok:
                    raise ValueError(
                        f"{example.example_id}: Layer-4 JSON target structure does not survive "
                        f"tokenizer encode/decode (error={parsed.error_message!r}). "
                        f"target={target[:300]!r} restored={restored[:300]!r}"
                    )
                exact_fixed = _nfc(parsed.fixed_answer) == _nfc(example.fixed_answer)
                if exact_fixed:
                    continue
                if normalize_text(parsed.fixed_answer) == normalize_text(example.fixed_answer):
                    whitespace_normalized += 1
                    continue
                if normalize_text(unicodedata.normalize("NFKC", parsed.fixed_answer)) == normalize_text(
                    unicodedata.normalize("NFKC", example.fixed_answer)
                ):
                    nfkc_normalized += 1
                    continue
                unknown = getattr(self.tokenizer, "unk_token_id", None)
                unknown_count = (
                    sum(int(index) == unknown for index in ids)
                    if unknown is not None
                    else 0
                )
                if unknown_count:
                    unk_targets += 1
                    if len(unk_sample_ids) < 5:
                        unk_sample_ids.append(example.example_id)
                    continue
                raise ValueError(
                    f"{example.example_id}: Layer-4 target fixed_answer altered by tokenizer. "
                    f"target={example.fixed_answer[:300]!r} restored={parsed.fixed_answer[:300]!r}"
                )
            if whitespace_normalized or nfkc_normalized or unk_targets:
                LOGGER.warning(
                    "Layer-4 Seq2Seq target tokenizer round-trip summary (%d examples): "
                    "whitespace_collapsed=%d, nfkc_normalized=%d, contains_unk=%d%s "
                    "(all JSON schemas and repair actions preserved)",
                    len(examples), whitespace_normalized, nfkc_normalized, unk_targets,
                    f" (sample_ids={unk_sample_ids})" if unk_sample_ids else "",
                )

        rows = []
        for index, example in enumerate(examples):
            row = {
                "example_id": example.example_id,
                "input_ids": encoded["input_ids"][index],
                "attention_mask": encoded["attention_mask"][index],
            }
            if labels is not None:
                row["labels"] = labels[index]
            rows.append(row)
        return Dataset.from_list(rows)

    def _warmup_steps(self, train_size: int) -> int:
        params = self.config.training.params
        if "warmup_steps" in params and int(params["warmup_steps"]) > 0:
            return int(params["warmup_steps"])
        ratio = float(params.get("warmup_ratio", 0.0))
        if ratio <= 0.0 or train_size <= 0:
            return int(params.get("warmup_steps", 0))
        batches_per_epoch = math.ceil(train_size / self.config.training.train_batch_size)
        updates_per_epoch = math.ceil(
            batches_per_epoch / self.config.training.gradient_accumulation_steps
        )
        total_update_steps = updates_per_epoch * self.config.training.epochs
        return math.ceil(total_update_steps * ratio)

    def _args(self, *, inference: bool, train_size: int = 0) -> Seq2SeqTrainingArguments:
        training = self.config.training
        params = training.params
        warmup_steps = 0 if inference else self._warmup_steps(train_size)
        if not inference:
            LOGGER.info("Layer-4 Seq2Seq scheduler warmup_steps=%d", warmup_steps)
        use_bf16 = bool(params.get("bf16", False))
        if use_bf16:
            import torch
            if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
                LOGGER.warning("GPU does not support bf16; falling back to fp32 (bf16=False)")
                use_bf16 = False
        return Seq2SeqTrainingArguments(
            output_dir=str(training.output_dir / "checkpoints"),
            num_train_epochs=training.epochs,
            learning_rate=training.learning_rate,
            per_device_train_batch_size=training.train_batch_size,
            per_device_eval_batch_size=(
                self.config.evaluation.batch_size if inference else training.eval_batch_size
            ),
            gradient_accumulation_steps=training.gradient_accumulation_steps,
            weight_decay=float(params.get("weight_decay", 0.01)),
            warmup_steps=warmup_steps,
            eval_strategy="no" if inference else "epoch",
            save_strategy="no" if inference else "epoch",
            logging_steps=int(params.get("logging_steps", 50)),
            load_best_model_at_end=(
                not inference and bool(params.get("load_best_model_at_end", True))
            ),
            metric_for_best_model=None if inference else "edit_f0_5",
            greater_is_better=None if inference else True,
            save_total_limit=int(params.get("save_total_limit", 2)),
            predict_with_generate=True,
            # T5/mT5 generation also includes the decoder-start token.
            generation_max_length=int(self.config.model.params.get("max_target_length", 512)) + 1,
            seed=training.seed,
            data_seed=training.seed,
            fp16=bool(params.get("fp16", False)),
            bf16=use_bf16,
            report_to=[],
            disable_tqdm=True,
            remove_unused_columns=True,
            restore_callback_states_from_checkpoint=True,
            save_only_model=False,
        )

    def _compute_metrics(self, prediction) -> dict[str, float]:
        if self._metric_examples is None:
            raise RuntimeError("Validation examples were not registered")
        ids = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
        decoded = self._decode_token_ids(ids)
        predictions = [
            parse_repair_output(text, example)
            for example, text in zip(self._metric_examples, decoded, strict=True)
        ]
        for item in [row for row in predictions if row.parse_error][:3]:
            LOGGER.warning(
                "Layer-4 Seq2Seq invalid generated JSON: example_id=%s raw_output=%r",
                item.example_id,
                (item.raw_output or "")[:500],
            )
        return validation_metrics(self._metric_examples, predictions)

    def _trainer(self, train=None, validation=None) -> Seq2SeqTrainer:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer must be loaded first")
        inference = train is None
        callbacks = []
        if not inference:
            patience = int(self.config.training.params.get("early_stopping_patience", 0))
            if patience > 0:
                callbacks.append(MinEpochEarlyStoppingCallback(
                    min_epochs=int(self.config.training.params.get("min_epochs", 0)),
                    patience=patience,
                    threshold=float(self.config.training.params.get("early_stopping_threshold", 0.0)),
                ))
            callbacks.append(EpochProgressCallback())
        trainer = Seq2SeqTrainer(
            model=self.model,
            args=self._args(inference=inference, train_size=0 if inference else len(train)),
            train_dataset=train,
            eval_dataset=validation,
            processing_class=self.tokenizer,
            data_collator=Layer4Seq2SeqCollator(self.tokenizer, model=self.model),
            compute_metrics=self._compute_metrics,
            callbacks=callbacks,
        )
        # T5/mT5 accepts **kwargs but computes an already-averaged CE loss and
        # ignores num_items_in_batch. Otherwise Trainer skips division by GA.
        trainer.model_accepts_loss_kwargs = False
        trainer.remove_callback(PrinterCallback)
        return trainer

    def _check_saved_tokenizer(self, directory: Path) -> None:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded")
        saved = self._load_tokenizer(directory, local_files_only=True)
        if saved.get_vocab() != self.tokenizer.get_vocab():
            raise ValueError(f"Incompatible Layer-4 Seq2Seq tokenizer in {directory}")

    def _check_resume_training_policy(self, directory: Path) -> None:
        saved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if saved.get("layer4_training_policy") != self.training_policy:
            raise ValueError(
                f"Incompatible Layer-4 checkpoint in {directory}: expected "
                f"layer4_training_policy={self.training_policy!r}"
            )

    def fit(
        self,
        train_examples: Sequence[RepairExample],
        validation_examples: Sequence[RepairExample],
    ) -> None:
        self._load_base()
        self._prepare_tokenizer_for_training(train_examples)
        self._metric_examples = list(validation_examples)
        train = self._dataset(train_examples, with_labels=True)
        validation = self._dataset(validation_examples, with_labels=True)
        self.trainer = self._trainer(train, validation)
        checkpoint_dir = self.config.training.output_dir / "checkpoints"
        resume = None
        value = self.config.training.params.get("resume_from_checkpoint", False)
        if value is True or str(value).lower() == "auto":
            resume = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.exists() else None
        elif value not in (False, None, "", "false", "none"):
            resume = str(Path(str(value)).resolve())
        if resume is not None:
            self._check_saved_tokenizer(Path(resume))
            self._check_resume_training_policy(Path(resume))
        self.trainer.train(resume_from_checkpoint=resume)

    def predict(self, examples: Sequence[RepairExample]) -> list[RepairPrediction]:
        if not examples:
            return []
        self._load_base()
        if self.trainer is None:
            self.trainer = self._trainer()
        output = self.trainer.predict(self._dataset(examples, with_labels=False))
        ids = output.predictions[0] if isinstance(output.predictions, tuple) else output.predictions
        decoded = self._decode_token_ids(ids)
        return [
            parse_repair_output(text, example)
            for example, text in zip(examples, decoded, strict=True)
        ]

    def save(self, output_dir: Path) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Cannot save an unloaded Layer-4 model")
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        write_json(output_dir / "adapter_metadata.json", {
            "task": self.task_name,
            "adapter": self.__class__.__name__,
            "input_mode": self.input_mode,
            "output_schema": self.output_schema_name,
            "selection_metric": "edit_f0_5",
            "validation_mode": "free_generation_repair",
            "tokenizer_policy": self.tokenizer_policy,
            "training_policy": getattr(self.model.config, "layer4_training_policy", self.training_policy),
        })

    def _validate_artifact_metadata(self, artifact_dir: Path) -> None:
        metadata_path = artifact_dir / "adapter_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing Layer-4 adapter metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("task") != self.task_name
            or metadata.get("input_mode") != self.input_mode
            or metadata.get("output_schema") != self.output_schema_name
        ):
            raise ValueError(
                f"Artifact in {artifact_dir} is incompatible with Layer-4 "
                f"input_mode={self.input_mode!r}, output_schema={self.output_schema_name!r}"
            )

    def load(self, artifact_dir: Path) -> None:
        if not artifact_dir.exists():
            raise FileNotFoundError(f"Artifact directory does not exist: {artifact_dir}")
        self._validate_artifact_metadata(artifact_dir)
        token = self._hf_token()
        self.tokenizer = self._load_tokenizer(artifact_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(artifact_dir, token=token)
        if getattr(self.model.config, "layer4_training_policy", None) != self.training_policy:
            raise ValueError(
                f"Artifact is not a compatible Layer-4 Seq2Seq model: {artifact_dir}"
            )
        self.trainer = None
