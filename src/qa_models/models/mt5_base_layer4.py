"""google/mt5-base response-level hallucination repair adapter."""

from __future__ import annotations

from qa_models.tasks.layer4.seq2seq_adapter import Seq2SeqLayer4Adapter

MT5_TRAINING_POLICY = "mt5-layer4-standard-json-seq2seq"


class MT5BaseLayer4Adapter(Seq2SeqLayer4Adapter):
    """google/mt5-base response-level hallucination repair (standard SentencePiece)."""

    training_policy = MT5_TRAINING_POLICY
    tokenizer_policy = "mt5-standard"
