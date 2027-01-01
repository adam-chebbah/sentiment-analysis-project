"""Phase 1: DziriBERT Transformer encoder with word-level subword mean pooling."""

from __future__ import annotations

import logging
from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

logger = logging.getLogger("aste.encoder")


def mean_pool_subwords_to_words(
    hidden_states: torch.Tensor,
    word_ids: torch.Tensor,
    n_words: int,
    row_id: str = "",
) -> torch.Tensor:
    """Mean-pool subword hidden states belonging to each original whitespace word.

    Args:
        hidden_states: Tensor of shape (seq_len, hidden_size) for one comment.
        word_ids: Long tensor of shape (seq_len,) with original word index >= 0,
                  and -1 for [CLS], [SEP], and [PAD] tokens (all excluded).
        n_words: Number of original whitespace-separated words in the comment.
        row_id: Optional identifier for alignment warnings.

    Returns:
        Tensor of shape (n_words, hidden_size).

    Raises:
        RuntimeError: If any word index in [0, n_words) has no mapped subword token.
                      We warn and fail explicitly instead of silently inventing vectors.
    """
    hidden_size = hidden_states.size(-1)
    if n_words == 0:
        return hidden_states.new_zeros((0, hidden_size))

    # Mask out special tokens and padding ([CLS], [SEP], [PAD] have word_id == -1)
    valid_mask = (word_ids >= 0) & (word_ids < n_words)
    valid_indices = valid_mask.nonzero(as_tuple=False).squeeze(-1)

    if valid_indices.numel() == 0:
        msg = (
            f"[{row_id}] Data-alignment warning: none of the {n_words} words mapped to any "
            "subword token after excluding [CLS], [SEP], and [PAD]."
        )
        logger.warning(msg)
        raise RuntimeError(msg)

    valid_wids = word_ids[valid_indices]
    valid_states = hidden_states[valid_indices]

    # Differentiable scatter-add mean pooling (preserves full gradient flow to encoder)
    sums = hidden_states.new_zeros((n_words, hidden_size))
    counts = hidden_states.new_zeros((n_words, 1))

    sums.index_add_(0, valid_wids, valid_states)
    ones = hidden_states.new_ones((valid_wids.size(0), 1))
    counts.index_add_(0, valid_wids, ones)

    missing_mask = (counts.squeeze(-1) == 0)
    if missing_mask.any():
        missing_idx = missing_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
        msg = (
            f"[{row_id}] Data-alignment warning: word index(es) {missing_idx} have no mapped "
            "subword tokens. Refusing to silently assign an arbitrary vector."
        )
        logger.warning(msg)
        raise RuntimeError(msg)

    return sums / counts


class DziriBERTEncoder(nn.Module):
    """Pretrained DziriBERT encoder producing word-level contextual vectors."""

    def __init__(
        self,
        model_name: str = "alger-ia/dziribert",
        freeze_encoder: bool = False,
        pretrained_model: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        if pretrained_model is not None:
            self.encoder = pretrained_model
            self.config = pretrained_model.config
        else:
            self.config = AutoConfig.from_pretrained(model_name)
            self.encoder = AutoModel.from_pretrained(model_name, config=self.config)

        # Always read hidden size dynamically from model config (never hardcoded)
        self.hidden_size: int = int(self.config.hidden_size)

        if freeze_encoder:
            logger.warning(
                "freeze_encoder=True! Standard ASTE training requires full fine-tuning "
                "(freeze_encoder=false). Proceeding only as an explicit ablation."
            )
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_ids: torch.Tensor,
        word_counts: List[int],
        row_ids: Optional[List[str]] = None,
    ) -> List[torch.Tensor]:
        """Encode a batch and return a list of (n_words_b, hidden_size) tensors."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        subword_hidden = outputs.last_hidden_state  # (B, L, H)

        word_reps: List[torch.Tensor] = []
        for b_idx, n_words in enumerate(word_counts):
            rid = row_ids[b_idx] if row_ids is not None else f"batch_{b_idx}"
            pooled = mean_pool_subwords_to_words(
                hidden_states=subword_hidden[b_idx],
                word_ids=word_ids[b_idx],
                n_words=n_words,
                row_id=rid,
            )
            word_reps.append(pooled)
        return word_reps
