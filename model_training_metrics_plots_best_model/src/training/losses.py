"""Combined mention + triplet loss (sum of NLL / multiclass cross-entropy) and class weights."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from src.models.aste_model import SampleModelOutput
from src.models.triplet_module import sample_negative_pairs
from src.utils import MENTION_CLASSES, TRIPLET_CLASSES


@dataclass
class LossBreakdown:
    """Loss tensors and scalar logs for a batch."""

    total_loss: torch.Tensor
    mention_loss: torch.Tensor
    triplet_loss: torch.Tensor
    n_spans: int
    n_pairs: int
    n_pairs_used: int


def compute_class_weights_from_counts(
    counts: List[int],
    scheme: str = "sqrt_inv",
    max_weight: float = 10.0,
) -> torch.Tensor:
    """Compute balanced class weights from training-split counts only.

    Schemes:
        - "sqrt_inv": sqrt(total / (num_classes * max(1, count)))
        - "inv_capped": min(max_weight, total / (num_classes * max(1, count)))
    Normalized so mean weight is 1.0, then capped at max_weight.
    """
    total = float(sum(counts))
    k = len(counts)
    if total <= 0:
        return torch.ones(k, dtype=torch.float32)

    weights = []
    for c in counts:
        denom = float(k * max(1, c))
        raw = total / denom
        if scheme == "sqrt_inv":
            w = math.sqrt(raw)
        elif scheme == "inv_capped":
            w = raw
        else:
            raise ValueError(f"Unknown weight_scheme '{scheme}'. Use 'sqrt_inv' or 'inv_capped'.")
        weights.append(min(float(max_weight), w))

    mean_w = sum(weights) / max(1, len(weights))
    if mean_w > 0:
        weights = [min(float(max_weight), w / mean_w) for w in weights]
    return torch.tensor(weights, dtype=torch.float32)


def compute_batch_loss(
    outputs: List[SampleModelOutput],
    lambda_mention: float = 1.0,
    lambda_triplet: float = 1.0,
    mention_class_weights: Optional[torch.Tensor] = None,
    triplet_class_weights: Optional[torch.Tensor] = None,
    negative_sampling_cfg: Optional[Dict] = None,
    is_training: bool = True,
    rng: Optional[random.Random] = None,
) -> LossBreakdown:
    """Compute L_total = lambda_mention * L_mention + lambda_triplet * L_triplet.

    Matches the paper's sum-of-NLL formulation over spans and candidate pairs, safely
    returning zero triplet loss when a comment or batch has no candidate pairs.
    """
    # Pick a valid reference device from outputs
    device = torch.device("cpu")
    for out in outputs:
        device = out.mention_logits.device
        break

    zero = torch.tensor(0.0, device=device, requires_grad=False)
    mention_losses: List[torch.Tensor] = []
    triplet_losses: List[torch.Tensor] = []

    total_spans = 0
    total_pairs = 0
    total_pairs_used = 0

    m_w = mention_class_weights.to(device) if mention_class_weights is not None else None
    t_w = triplet_class_weights.to(device) if triplet_class_weights is not None else None

    use_neg_sampling = (
        is_training
        and negative_sampling_cfg is not None
        and bool(negative_sampling_cfg.get("enabled", False))
    )
    neg_ratio = float((negative_sampling_cfg or {}).get("neg_to_pos_ratio", 10.0))
    min_negs = int((negative_sampling_cfg or {}).get("min_negatives_per_comment", 5))

    for out in outputs:
        # Mention loss: sum of NLL over all enumerated spans
        if out.mention_logits.size(0) > 0 and out.mention_labels is not None:
            m_loss = F.cross_entropy(
                out.mention_logits,
                out.mention_labels,
                weight=m_w,
                reduction="sum",
            )
            mention_losses.append(m_loss)
            total_spans += int(out.mention_logits.size(0))

        # Triplet loss: sum of NLL over candidate pairs (safe zero when pool is empty)
        n_p = int(out.triplet_logits.size(0))
        total_pairs += n_p
        if n_p > 0 and out.triplet_labels is not None:
            logits = out.triplet_logits
            labels = out.triplet_labels
            if use_neg_sampling:
                keep_mask = sample_negative_pairs(
                    labels,
                    neg_to_pos_ratio=neg_ratio,
                    min_negatives=min_negs,
                    rng=rng,
                )
                logits = logits[keep_mask]
                labels = labels[keep_mask]

            if logits.size(0) > 0:
                t_loss = F.cross_entropy(
                    logits,
                    labels,
                    weight=t_w,
                    reduction="sum",
                )
                triplet_losses.append(t_loss)
                total_pairs_used += int(logits.size(0))

    # Sum across comments in the batch normalized by batch size for stable LR across batch sizes
    batch_size = max(1, len(outputs))
    mention_loss = torch.stack(mention_losses).sum() / batch_size if mention_losses else zero
    triplet_loss = torch.stack(triplet_losses).sum() / batch_size if triplet_losses else zero

    total_loss = lambda_mention * mention_loss + lambda_triplet * triplet_loss
    return LossBreakdown(
        total_loss=total_loss,
        mention_loss=mention_loss,
        triplet_loss=triplet_loss,
        n_spans=total_spans,
        n_pairs=total_pairs,
        n_pairs_used=total_pairs_used,
    )


def summarize_class_counts_for_weights(
    mention_counts: Dict[str, int],
    triplet_counts: Dict[str, int],
    scheme: str = "sqrt_inv",
    max_weight: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """Build mention and triplet weight tensors aligned to canonical class order."""
    m_list = [mention_counts.get(c, 0) for c in MENTION_CLASSES]
    t_list = [triplet_counts.get(c, 0) for c in TRIPLET_CLASSES]
    return {
        "mention": compute_class_weights_from_counts(m_list, scheme=scheme, max_weight=max_weight),
        "triplet": compute_class_weights_from_counts(t_list, scheme=scheme, max_weight=max_weight),
    }
