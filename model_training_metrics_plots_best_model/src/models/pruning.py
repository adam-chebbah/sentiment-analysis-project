"""Phase 2c: Dual-channel Top-K span pruning with optional training-only gold injection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

import torch

from src.utils import MENTION_LABEL2ID


@dataclass
class PruningResult:
    """Outputs and diagnostics from dual-channel Top-K pruning for one comment."""

    k: int
    # Ordinary Top-K selected indices (into enumerated spans list), BEFORE gold injection
    topk_target_indices: List[int]
    topk_opinion_indices: List[int]
    # Final pool indices used downstream (equals topk_* during eval/test/inference)
    target_pool_indices: List[int]
    opinion_pool_indices: List[int]
    # Corresponding (start, end) span tuples
    target_pool_spans: List[Tuple[int, int]]
    opinion_pool_spans: List[Tuple[int, int]]
    # Injection diagnostics
    gold_injection_used: bool
    n_gold_targets_in_candidates: int
    n_gold_targets_retained_before_injection: int
    n_gold_targets_injected: int
    n_gold_opinions_in_candidates: int
    n_gold_opinions_retained_before_injection: int
    n_gold_opinions_injected: int


def compute_top_k(n_words: int, pruning_ratio: float) -> int:
    """Compute K = max(1, ceil(z * n)) using whitespace word count n (NOT subword count)."""
    if n_words <= 0:
        return 0
    return max(1, int(math.ceil(pruning_ratio * n_words)))


def dual_channel_prune(
    mention_probs: torch.Tensor,
    spans: List[Tuple[int, int]],
    n_words: int,
    pruning_ratio: float = 0.5,
    inject_gold: bool = False,
    gold_target_spans: Optional[List[Tuple[int, int]]] = None,
    gold_opinion_spans: Optional[List[Tuple[int, int]]] = None,
) -> PruningResult:
    """Independently select Top-K target and opinion candidate span pools.

    Note on gradient flow:
        Selection indices are detached discrete choices, so triplet loss does NOT
        propagate gradients back through Top-K ranking scores into the mention FFNN.
        Downstream pair representations still index differentiable `span_reps`, so
        triplet loss DOES update the shared DziriBERT encoder (and width embeddings).
    """
    num_spans = len(spans)
    k = compute_top_k(n_words, pruning_ratio)
    k_eff = min(k, num_spans)

    if num_spans == 0 or k_eff == 0:
        return PruningResult(
            k=k,
            topk_target_indices=[],
            topk_opinion_indices=[],
            target_pool_indices=[],
            opinion_pool_indices=[],
            target_pool_spans=[],
            opinion_pool_spans=[],
            gold_injection_used=inject_gold,
            n_gold_targets_in_candidates=0,
            n_gold_targets_retained_before_injection=0,
            n_gold_targets_injected=0,
            n_gold_opinions_in_candidates=0,
            n_gold_opinions_retained_before_injection=0,
            n_gold_opinions_injected=0,
        )

    target_cls = MENTION_LABEL2ID["Target"]
    opinion_cls = MENTION_LABEL2ID["Opinion"]

    # Detach scores explicitly because Top-K selection is discrete
    with torch.no_grad():
        target_scores = mention_probs[:, target_cls].detach()
        opinion_scores = mention_probs[:, opinion_cls].detach()

        topk_t = torch.topk(target_scores, k=k_eff, sorted=True).indices.tolist()
        topk_o = torch.topk(opinion_scores, k=k_eff, sorted=True).indices.tolist()

    span_to_idx = {sp: idx for idx, sp in enumerate(spans)}
    gold_t_set: Set[Tuple[int, int]] = set(gold_target_spans or [])
    gold_o_set: Set[Tuple[int, int]] = set(gold_opinion_spans or [])

    gold_t_cand_indices = [span_to_idx[sp] for sp in gold_t_set if sp in span_to_idx]
    gold_o_cand_indices = [span_to_idx[sp] for sp in gold_o_set if sp in span_to_idx]

    topk_t_set = set(topk_t)
    topk_o_set = set(topk_o)
    n_t_retained = sum(1 for idx in gold_t_cand_indices if idx in topk_t_set)
    n_o_retained = sum(1 for idx in gold_o_cand_indices if idx in topk_o_set)

    # Deduplicated pools preserving rank order
    final_t = list(topk_t)
    final_o = list(topk_o)
    n_t_injected = 0
    n_o_injected = 0

    if inject_gold:
        for idx in gold_t_cand_indices:
            if idx not in topk_t_set:
                final_t.append(idx)
                topk_t_set.add(idx)
                n_t_injected += 1
        for idx in gold_o_cand_indices:
            if idx not in topk_o_set:
                final_o.append(idx)
                topk_o_set.add(idx)
                n_o_injected += 1

    return PruningResult(
        k=k,
        topk_target_indices=topk_t,
        topk_opinion_indices=topk_o,
        target_pool_indices=final_t,
        opinion_pool_indices=final_o,
        target_pool_spans=[spans[i] for i in final_t],
        opinion_pool_spans=[spans[i] for i in final_o],
        gold_injection_used=inject_gold,
        n_gold_targets_in_candidates=len(gold_t_cand_indices),
        n_gold_targets_retained_before_injection=n_t_retained,
        n_gold_targets_injected=n_t_injected,
        n_gold_opinions_in_candidates=len(gold_o_cand_indices),
        n_gold_opinions_retained_before_injection=n_o_retained,
        n_gold_opinions_injected=n_o_injected,
    )
