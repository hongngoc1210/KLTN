"""ViCLSR models and adapters for Layers 1, 2 and 3.

The upstream checkpoint is XLM-RoBERTa-large plus a contrastively trained
``mlp.dense`` projection.  Generic AutoModel task heads silently discard that
projection, so these local heads preserve and fine-tune it for every layer.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from transformers import AutoTokenizer, XLMRobertaModel, XLMRobertaPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput, TokenClassifierOutput

from qa_models.src.labels import ID_TO_LABEL as LAYER1_ID_TO_LABEL
from qa_models.src.labels import LABELS as LAYER1_LABELS
from qa_models.src.labels import LABEL_TO_ID as LAYER1_LABEL_TO_ID
from qa_models.tasks.layer1.encoder_adapter import EncoderLayer1Adapter
from qa_models.tasks.layer2.encoder_adapter import BIO_LABELS, BIO_TO_ID, ID_TO_BIO, JointBIOLayer2Adapter
from qa_models.tasks.layer3.encoder_adapter import EncoderLayer3Adapter
from qa_models.tasks.layer3.records import SPAN_END, SPAN_START


LOGGER = logging.getLogger("qa_models.viclsr")


class ViCLSRProjectionHead(nn.Module):
    """Keep the checkpoint-compatible ``mlp.dense`` parameter names."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.dense(features)


class ViCLSRForSequenceClassification(XLMRobertaPreTrainedModel):
    """Sequence classifier on the pretrained ViCLSR projected CLS vector."""

    # Forward computes an already-averaged loss and does not consume
    # num_items_in_batch; keep HF Trainer gradient-accumulation scaling intact.
    accepts_loss_kwargs = False

    def __init__(self, config) -> None:
        super().__init__(config)
        self.num_labels = config.num_labels
        self.roberta = XLMRobertaModel(config, add_pooling_layer=False)
        self.mlp = ViCLSRProjectionHead(config.hidden_size)
        dropout = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        kwargs.pop("num_items_in_batch", None)
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )
        projected_cls = self.mlp(outputs.last_hidden_state[:, 0])
        logits = self.classifier(self.dropout(projected_cls))

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif labels.dtype in (torch.long, torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"
            if self.config.problem_type == "regression":
                loss = MSELoss()(logits.squeeze(), labels.squeeze())
            elif self.config.problem_type == "single_label_classification":
                loss = CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))
            else:
                loss = BCEWithLogitsLoss()(logits, labels)

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class ViCLSRForTokenClassification(XLMRobertaPreTrainedModel):
    """BIO classifier that applies the learned projection token-wise."""

    accepts_loss_kwargs = False

    def __init__(self, config) -> None:
        super().__init__(config)
        self.num_labels = config.num_labels
        self.roberta = XLMRobertaModel(config, add_pooling_layer=False)
        self.mlp = ViCLSRProjectionHead(config.hidden_size)
        dropout = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        **kwargs,
    ) -> TokenClassifierOutput:
        kwargs.pop("num_items_in_batch", None)
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )
        projected_tokens = self.mlp(outputs.last_hidden_state)
        logits = self.classifier(self.dropout(projected_tokens))
        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            loss = CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))
        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class _ViCLSRAdapterMixin:
    """Shared public-checkpoint and artifact loading behavior."""

    def _viclsr_kwargs(self) -> dict:
        params = self.config.model.params
        return {
            "token": self._get_hf_token(),
            "trust_remote_code": bool(params.get("trust_remote_code", False)),
        }

    def _load_tokenizer(self, source: str | Path, *, require_fast: bool = False):
        tokenizer = AutoTokenizer.from_pretrained(
            source,
            use_fast=True if require_fast else bool(self.config.model.params.get("use_fast", True)),
            **self._viclsr_kwargs(),
        )
        if require_fast and not getattr(tokenizer, "is_fast", False):
            raise RuntimeError("Layer-2 BIO alignment requires a fast tokenizer")
        return tokenizer

    def _create_trainer(self, train_dataset=None, eval_dataset=None):
        trainer = super()._create_trainer(train_dataset, eval_dataset)
        # ViCLSR task heads compute mean-reduced CE loss and ignore
        # num_items_in_batch, so Trainer must apply GA division itself.
        trainer.model_accepts_loss_kwargs = False
        return trainer


class ViCLSRLayer1Adapter(_ViCLSRAdapterMixin, EncoderLayer1Adapter):
    """ViCLSR response-level hallucination classifier."""

    def _load_model_and_tokenizer(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        self.tokenizer = self._load_tokenizer(self.config.model.checkpoint)
        self.model = ViCLSRForSequenceClassification.from_pretrained(
            self.config.model.checkpoint,
            num_labels=len(LAYER1_LABELS),
            label2id=LAYER1_LABEL_TO_ID,
            id2label=LAYER1_ID_TO_LABEL,
            use_safetensors=False,
            **self._viclsr_kwargs(),
        )

    def load(self, artifact_dir: Path) -> None:
        model_dir = self._resolve_model_load_directory(artifact_dir)
        try:
            self.tokenizer = self._load_tokenizer(model_dir)
        except (ValueError, OSError):
            self.tokenizer = self._load_tokenizer(self.config.model.checkpoint)
        self.model = ViCLSRForSequenceClassification.from_pretrained(
            model_dir, **self._viclsr_kwargs(),
        )
        if self.model.config.label2id != LAYER1_LABEL_TO_ID:
            raise ValueError("Artifact is not a compatible ViCLSR Layer-1 model")
        self.trainer = None


class ViCLSRLayer2Adapter(_ViCLSRAdapterMixin, JointBIOLayer2Adapter):
    """ViCLSR joint answer-span/context-evidence BIO tagger."""

    def _load_model_and_tokenizer(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        self.tokenizer = self._load_tokenizer(self.config.model.checkpoint, require_fast=True)
        self.model = ViCLSRForTokenClassification.from_pretrained(
            self.config.model.checkpoint,
            num_labels=len(BIO_LABELS),
            label2id=BIO_TO_ID,
            id2label=ID_TO_BIO,
            use_safetensors=False,
            **self._viclsr_kwargs(),
        )

    def load(self, artifact_dir: Path) -> None:
        model_dir = self._resolve_model_load_directory(artifact_dir)
        try:
            self.tokenizer = self._load_tokenizer(model_dir, require_fast=True)
        except (ValueError, OSError):
            self.tokenizer = self._load_tokenizer(self.config.model.checkpoint, require_fast=True)
        self.model = ViCLSRForTokenClassification.from_pretrained(
            model_dir, **self._viclsr_kwargs(),
        )
        if self.model.config.label2id != BIO_TO_ID:
            raise ValueError("Artifact is not a compatible ViCLSR Layer-2 model")
        self.trainer = None


class ViCLSRLayer3Adapter(_ViCLSRAdapterMixin, EncoderLayer3Adapter):
    """ViCLSR five-class diagnosis classifier over marked gold spans."""

    def _load_model_and_tokenizer(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        self.tokenizer = self._load_tokenizer(self.config.model.checkpoint)
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": [SPAN_START, SPAN_END]}
        )
        self.model = ViCLSRForSequenceClassification.from_pretrained(
            self.config.model.checkpoint,
            num_labels=len(self.labels),
            label2id=self.label_to_id,
            id2label=self.id_to_label,
            use_safetensors=False,
            **self._viclsr_kwargs(),
        )
        self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)

    def load(self, artifact_dir: Path) -> None:
        model_dir = self._resolve_model_load_directory(artifact_dir)
        self.tokenizer = self._load_tokenizer(model_dir)
        self.model = ViCLSRForSequenceClassification.from_pretrained(
            model_dir, **self._viclsr_kwargs(),
        )
        if self.model.config.label2id != self.label_to_id:
            raise ValueError("Artifact is not a compatible ViCLSR Layer-3 model")
        for marker in (SPAN_START, SPAN_END):
            if marker not in self.tokenizer.get_vocab():
                raise ValueError(f"Artifact tokenizer is missing {marker}")
        self.trainer = None
