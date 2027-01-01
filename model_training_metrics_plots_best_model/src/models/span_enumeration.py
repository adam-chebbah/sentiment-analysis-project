"""Phase 2a: Span enumeration and endpoint + width-embedding span representations."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


def enumerate_spans(n_words: int, max_span_width: int) -> List[Tuple[int, int]]:
    """Enumerate all contiguous inclusive spans (i, j) with 1 <= j - i + 1 <= max_span_width.

    Returns:
        List of (start, end) inclusive word-index tuples in deterministic order.
    """
    if n_words <= 0 or max_span_width <= 0:
        return []
    spans: List[Tuple[int, int]] = []
    for i in range(n_words):
        max_j = min(n_words - 1, i + max_span_width - 1)
        for j in range(i, max_j + 1):
            spans.append((i, j))
    return spans


class SpanRepresentationBuilder(nn.Module):
    """Builds endpoint span representations: S_(i,j) = [x_i ; x_j ; f_width(j - i + 1)].

    For singleton spans (i == j), x_i is concatenated twice: [x_i ; x_i ; f_width(1)].
    """

    def __init__(
        self,
        hidden_size: int,
        max_span_width: int = 8,
        width_embedding_dim: int = 32,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.max_span_width = int(max_span_width)
        self.width_embedding_dim = int(width_embedding_dim)
        # Index 0 unused; widths 1..max_span_width map to embeddings 1..max_span_width
        self.width_embedding = nn.Embedding(self.max_span_width + 1, self.width_embedding_dim)
        self.span_dim = 2 * self.hidden_size + self.width_embedding_dim

    def forward(
        self,
        word_reps: torch.Tensor,
        spans: List[Tuple[int, int]],
    ) -> torch.Tensor:
        """Compute span representation tensor of shape (num_spans, 2*H + width_dim)."""
        if len(spans) == 0:
            return word_reps.new_zeros((0, self.span_dim))

        device = word_reps.device
        starts = torch.tensor([s[0] for s in spans], dtype=torch.long, device=device)
        ends = torch.tensor([s[1] for s in spans], dtype=torch.long, device=device)
        widths = (ends - starts + 1).clamp(min=1, max=self.max_span_width)

        x_start = word_reps[starts]           # (num_spans, H)
        x_end = word_reps[ends]               # (num_spans, H); repeats x_i when i == j
        w_emb = self.width_embedding(widths)  # (num_spans, width_dim)

        return torch.cat([x_start, x_end, w_emb], dim=-1)
