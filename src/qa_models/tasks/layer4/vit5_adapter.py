"""Standalone ViT5 sequence-to-sequence adapter for response-level Layer-4 repair."""

from __future__ import annotations

import logging
import unicodedata
from pathlib import Path
from typing import Sequence

import torch
from tokenizers import AddedToken, decoders, pre_tokenizers
from transformers import AutoModelForSeq2SeqLM, PreTrainedTokenizerFast, set_seed

from qa_models.prompts.layer4_repair import SEQ2SEQ_PREFIX
from qa_models.tasks.layer4.records import RepairExample
from qa_models.tasks.layer4.seq2seq_adapter import Seq2SeqLayer4Adapter, _nfc

LOGGER = logging.getLogger("qa_models.layer4.vit5")
JSON_TOKENIZER_POLICY = "layer4-vit5-json-sentinel-codec"
VIT5_TRAINING_POLICY = "layer4-vit5-sentinel-json-seq2seq"
JSON_SENTINELS = {"{": "<extra_id_0>", "}": "<extra_id_1>", "\\": "<extra_id_2>"}


class ViT5Layer4Adapter(Seq2SeqLayer4Adapter):
    """VietAI/vit5-base adapter with lossless JSON sentinel tokenization."""

    training_policy = VIT5_TRAINING_POLICY
    tokenizer_policy = JSON_TOKENIZER_POLICY

    def __init__(self, config) -> None:
        super().__init__(config)
        self._json_sentinels: dict[str, str] = {}

    def _load_base(self) -> None:
        if self.tokenizer is not None and self.model is not None:
            return
        set_seed(self.config.training.seed)
        token = self._hf_token()
        # transformers 5 maps this legacy checkpoint to T5Tokenizer whose
        # constructor rejects ViT5's dict vocab metadata; load tokenizer.json
        # directly via PreTrainedTokenizerFast to preserve exact token IDs.
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
            self.config.model.checkpoint,
            token=token,
        )
        self._configure_json_tokenizer()
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config.model.checkpoint,
            token=token,
        )
        self.model.config.layer4_training_policy = self.training_policy
        self._resize_token_embeddings()

    def _configure_json_tokenizer(self) -> None:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded")
        self.tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement="▁", prepend_scheme="first"
        )
        self.tokenizer.backend_tokenizer.decoder = decoders.Metaspace(
            replacement="▁", prepend_scheme="first"
        )
        self._register_json_sentinels()
        self.tokenizer.init_kwargs["layer4_json_tokenizer_policy"] = JSON_TOKENIZER_POLICY

    def _register_json_sentinels(self) -> None:
        unknown = self.tokenizer.unk_token_id
        ids = [self.tokenizer.convert_tokens_to_ids(token) for token in JSON_SENTINELS.values()]
        if any(index is None or index == unknown for index in ids) or len(set(ids)) != 3:
            raise ValueError("ViT5 JSON requires three pretrained T5 sentinel tokens")
        self._json_sentinels = dict(JSON_SENTINELS)

    def _model_text(self, text: str) -> str:
        """Lossless sentinel serialization for JSON syntax characters."""
        for token in set(self.tokenizer.all_special_tokens) | set(self._json_sentinels.values()):
            if token:
                escaped = f"\\u{ord(token[0]):04x}" + token[1:]
                text = text.replace(token, escaped)
        return text.translate(str.maketrans(self._json_sentinels))

    def _add_lossless_characters(self, characters: Sequence[str]) -> int:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded")
        if not characters:
            return 0
        encoded = self.tokenizer(list(characters), add_special_tokens=False)["input_ids"]
        decoded = self.tokenizer.batch_decode(
            encoded, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return self.tokenizer.add_tokens([
            AddedToken(character, normalized=False, special=False)
            for character, value in zip(characters, decoded, strict=True)
            if character != value
        ])

    def _resize_token_embeddings(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer must be loaded first")
        current_size = self.model.get_input_embeddings().num_embeddings
        if len(self.tokenizer) > current_size:
            self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
            self._initialize_added_embeddings(current_size)

    def _initialize_added_embeddings(self, original_size: int) -> None:
        weights = self.model.get_input_embeddings().weight
        aliases = {
            "“": ('"',), "”": ('"',), "‘": ("'",), "’": ("'",),
            "–": ("-",), "—": ("-",), "−": ("-",), "…": ("...",),
        }
        unknown = self.tokenizer.unk_token_id
        if unknown is None or unknown >= original_size:
            raise ValueError("ViT5 requires a pretrained UNK embedding")
        with torch.no_grad():
            for index in range(original_size, len(self.tokenizer)):
                character = self.tokenizer.convert_ids_to_tokens(index)
                candidates = aliases.get(
                    character, (unicodedata.normalize("NFKC", character),)
                )
                donors = [unknown]
                for candidate in candidates:
                    token_id = self.tokenizer.convert_tokens_to_ids(candidate)
                    if token_id is not None and token_id != unknown and token_id < original_size:
                        donors = [token_id]
                        break
                    ids = self.tokenizer(candidate, add_special_tokens=False)["input_ids"]
                    if ids and all(0 <= value < original_size and value != unknown for value in ids):
                        donors = ids
                        break
                reference = weights[donors].mean(dim=0)
                noise = torch.randn_like(reference) * reference.std().clamp_min(0.1) * 0.01
                weights[index].copy_(reference + noise)

    def _prepare_tokenizer_for_training(self, examples: Sequence[RepairExample]) -> None:
        """Extend tokenizer only from training data and prompt prefix."""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded")
        texts = [SEQ2SEQ_PREFIX]
        for example in examples:
            texts.extend((example.question, example.answer, example.context, example.fixed_answer))
            for error in example.errors:
                texts.append(error.span)
                if error.evidence:
                    texts.append(error.evidence)
                if error.diagnosis:
                    texts.append(error.diagnosis)
        characters = sorted({
            character
            for text in texts
            for character in _nfc(text)
            if character not in {" ", *JSON_SENTINELS}
        })
        added = self._add_lossless_characters(characters)
        self._resize_token_embeddings()
        LOGGER.info("ViT5 Layer-4 JSON tokenizer: added %d training characters", added)

    def _decode_token_ids(self, token_ids) -> list[str]:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded")
        preserved_special_ids = {
            self.tokenizer.convert_tokens_to_ids(token) for token in self._json_sentinels.values()
        }
        if self.tokenizer.unk_token_id is not None:
            preserved_special_ids.add(self.tokenizer.unk_token_id)
        removable = set(self.tokenizer.all_special_ids) - preserved_special_ids
        safe_ids = [
            [int(index) for index in row if int(index) >= 0 and int(index) not in removable]
            for row in token_ids
        ]
        decoded = self.tokenizer.batch_decode(
            safe_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        for char, token in self._json_sentinels.items():
            decoded = [text.replace(token, char) for text in decoded]
        return decoded

    def _check_saved_tokenizer(self, directory: Path) -> None:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded")
        saved = PreTrainedTokenizerFast.from_pretrained(directory, local_files_only=True)
        if (
            saved.init_kwargs.get("layer4_json_tokenizer_policy") != JSON_TOKENIZER_POLICY
            or saved.get_vocab() != self.tokenizer.get_vocab()
        ):
            raise ValueError(
                f"Incompatible ViT5 Layer-4 tokenizer in {directory}. "
                "Use a fresh training.output_dir and resume_from_checkpoint=false."
            )

    def load(self, artifact_dir: Path) -> None:
        if not artifact_dir.exists():
            raise FileNotFoundError(f"Artifact directory does not exist: {artifact_dir}")
        self._validate_artifact_metadata(artifact_dir)
        token = self._hf_token()
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
            artifact_dir,
            token=token,
        )
        self._check_saved_tokenizer(artifact_dir)
        self._register_json_sentinels()
        self.model = AutoModelForSeq2SeqLM.from_pretrained(artifact_dir, token=token)
        if getattr(self.model.config, "layer4_training_policy", None) != self.training_policy:
            raise ValueError(f"Artifact is not a compatible ViT5 Layer-4 model: {artifact_dir}")
        self.trainer = None
