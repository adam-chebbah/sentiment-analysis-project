"""Phase 2b: Mention-classification FFNN (AOTE): Target | Opinion | Invalid."""

from __future__ import annotations

from typing import List, Set, Tuple

import torch
import torch.nn as nn

from src.utils import MENTION_LABEL2ID


def _make_activation(name: str) -> nn.Module:
    lower = name.lower()
    if lower == "gelu":
        return nn.GELU()
    if lower == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation '{name}'. Use 'gelu' or 'relu'.")


class MentionClassifier(nn.Module):
    """Three-class mutually exclusive mention FFNN over candidate spans.

    Outputs 3 logits corresponding to [Target, Opinion, Invalid].
    Uses softmax probabilities for ranking/evaluation and cross-entropy for training.
    """

    def __init__(
        self,
        span_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(span_dim, hidden_dim),
            _make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(MENTION_LABEL2ID)),
        )

    def forward(self, span_reps: torch.Tensor) -> torch.Tensor:
        """Return mention logits of shape (num_spans, 3)."""
        if span_reps.size(0) == 0:
            return span_reps.new_zeros((0, len(MENTION_LABEL2ID)))
        return self.net(span_reps)


def build_mention_labels(
    spans: List[Tuple[int, int]],
    gold_target_spans: List[Tuple[int, int]],
    gold_opinion_spans: List[Tuple[int, int]],
    device: torch.device,
) -> torch.Tensor:
    """Assign each enumerated span its mutually exclusive gold class ID.

    Priority if a rare conflicting span is both gold target and gold opinion: Target
    (already flagged by validate_data.py and ASTEDataset).
    """
    t_set: Set[Tuple[int, int]] = set(gold_target_spans)
    o_set: Set[Tuple[int, int]] = set(gold_opinion_spans)
    target_id = MENTION_LABEL2ID["Target"]
    opinion_id = MENTION_LABEL2ID["Opinion"]
    invalid_id = MENTION_LABEL2ID["Invalid"]

    labels = []
    for sp in spans:
        if sp in t_set:
            labels.append(target_id)
        elif sp in o_set:
            labels.append(opinion_id)
        else:
            labels.append(invalid_id)
    return torch.tensor(labels, dtype=torch.long, device=device)
