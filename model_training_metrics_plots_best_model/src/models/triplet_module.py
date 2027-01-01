"""Phase 3: Candidate pair generation, distance-embedded representation, and triplet FFNN."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.data.load_annotations import Triplet
from src.utils import TRIPLET_LABEL2ID


def compute_span_distance(
    target_span: Tuple[int, int],
    opinion_span: Tuple[int, int],
) -> int:
    """Paper distance definition: min(abs(b - c), abs(a - d)) for [a,b] and [c,d]."""
    a, b = target_span
    c, d = opinion_span
    return min(abs(b - c), abs(a - d))


def build_candidate_pairs(
    target_pool_indices: List[int],
    opinion_pool_indices: List[int],
    target_pool_spans: List[Tuple[int, int]],
    opinion_pool_spans: List[Tuple[int, int]],
) -> Tuple[List[Tuple[int, int]], List[Tuple[Tuple[int, int], Tuple[int, int]]], List[int]]:
    """Generate Cartesian product S_t × S_o along with span tuples and distances."""
    pair_indices: List[Tuple[int, int]] = []
    pair_spans: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    distances: List[int] = []

    for t_idx, t_sp in zip(target_pool_indices, target_pool_spans):
        for o_idx, o_sp in zip(opinion_pool_indices, opinion_pool_spans):
            pair_indices.append((t_idx, o_idx))
            pair_spans.append((t_sp, o_sp))
            distances.append(compute_span_distance(t_sp, o_sp))

    return pair_indices, pair_spans, distances


def build_pair_labels(
    pair_spans: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    gold_triplets: List[Triplet],
    device: torch.device,
) -> torch.Tensor:
    """Assign each candidate pair its mutually exclusive gold relation label."""
    gold_map: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {}
    for t in gold_triplets:
        key = (t.target_span, t.opinion_span)
        gold_map[key] = TRIPLET_LABEL2ID[t.sentiment]

    invalid_id = TRIPLET_LABEL2ID["Invalid"]
    labels = [gold_map.get(ps, invalid_id) for ps in pair_spans]
    return torch.tensor(labels, dtype=torch.long, device=device)


def sample_negative_pairs(
    pair_labels: torch.Tensor,
    neg_to_pos_ratio: float = 10.0,
    min_negatives: int = 5,
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """Return boolean mask keeping all positive pairs and a controlled subset of Invalid pairs.

    Training-only aid; never used during validation, test, or inference.
    """
    invalid_id = TRIPLET_LABEL2ID["Invalid"]
    n_pairs = pair_labels.size(0)
    if n_pairs == 0:
        return torch.zeros((0,), dtype=torch.bool, device=pair_labels.device)

    pos_indices = (pair_labels != invalid_id).nonzero(as_tuple=False).squeeze(-1).tolist()
    neg_indices = (pair_labels == invalid_id).nonzero(as_tuple=False).squeeze(-1).tolist()

    n_keep_neg = max(min_negatives, int(round(neg_to_pos_ratio * len(pos_indices))))
    if len(neg_indices) <= n_keep_neg:
        return torch.ones((n_pairs,), dtype=torch.bool, device=pair_labels.device)

    chooser = rng if rng is not None else random
    kept_neg = chooser.sample(neg_indices, n_keep_neg)
    mask = torch.zeros((n_pairs,), dtype=torch.bool, device=pair_labels.device)
    if pos_indices:
        mask[pos_indices] = True
    if kept_neg:
        mask[kept_neg] = True
    return mask


def _make_activation(name: str) -> nn.Module:
    lower = name.lower()
    if lower == "gelu":
        return nn.GELU()
    if lower == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation '{name}'. Use 'gelu' or 'relu'.")


class TripletClassifier(nn.Module):
    """Pair representation + 4-class mutually exclusive triplet FFNN.

    G_(t,o) = [S_target ; S_opinion ; f_distance(min(|b-c|, |a-d|))]
    Outputs 4 logits corresponding to [Pos, Neg, Neu, Invalid].
    """

    def __init__(
        self,
        span_dim: int,
        distance_embedding_dim: int = 32,
        max_distance_bucket: int = 64,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.span_dim = int(span_dim)
        self.distance_embedding_dim = int(distance_embedding_dim)
        self.max_distance_bucket = int(max_distance_bucket)
        # Buckets 0..max_distance_bucket (inclusive) -> size max_distance_bucket + 1
        self.distance_embedding = nn.Embedding(
            self.max_distance_bucket + 1, self.distance_embedding_dim
        )
        self.pair_dim = 2 * self.span_dim + self.distance_embedding_dim

        self.net = nn.Sequential(
            nn.Linear(self.pair_dim, hidden_dim),
            _make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(TRIPLET_LABEL2ID)),
        )

    def forward(
        self,
        span_reps: torch.Tensor,
        pair_indices: List[Tuple[int, int]],
        distances: List[int],
    ) -> torch.Tensor:
        """Compute triplet logits of shape (num_pairs, 4)."""
        if len(pair_indices) == 0:
            return span_reps.new_zeros((0, len(TRIPLET_LABEL2ID)))

        device = span_reps.device
        t_idx = torch.tensor([p[0] for p in pair_indices], dtype=torch.long, device=device)
        o_idx = torch.tensor([p[1] for p in pair_indices], dtype=torch.long, device=device)
        dist_tensor = torch.tensor(distances, dtype=torch.long, device=device).clamp(
            min=0, max=self.max_distance_bucket
        )

        s_t = span_reps[t_idx]                        # (P, span_dim)
        s_o = span_reps[o_idx]                        # (P, span_dim)
        d_emb = self.distance_embedding(dist_tensor)  # (P, dist_dim)

        pair_reps = torch.cat([s_t, s_o, d_emb], dim=-1)
        return self.net(pair_reps)
