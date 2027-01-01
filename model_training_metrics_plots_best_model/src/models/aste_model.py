"""End-to-end span-based ASTE model combining DziriBERT, Mention FFNN, Pruning, and Triplet FFNN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.load_annotations import Triplet
from src.models.dziribert_encoder import DziriBERTEncoder
from src.models.mention_module import MentionClassifier, build_mention_labels
from src.models.pruning import PruningResult, dual_channel_prune
from src.models.span_enumeration import SpanRepresentationBuilder, enumerate_spans
from src.models.triplet_module import TripletClassifier, build_candidate_pairs, build_pair_labels
from src.utils import save_json


@dataclass
class SampleModelOutput:
    """Complete intermediate and final tensors/metadata for one comment."""

    spans: List[Tuple[int, int]]
    mention_logits: torch.Tensor        # (num_spans, 3)
    mention_probs: torch.Tensor         # (num_spans, 3)
    mention_labels: Optional[torch.Tensor]
    pruning: PruningResult
    pair_indices: List[Tuple[int, int]]
    pair_spans: List[Tuple[Tuple[int, int], Tuple[int, int]]]
    pair_distances: List[int]
    triplet_logits: torch.Tensor        # (num_pairs, 4)
    triplet_probs: torch.Tensor         # (num_pairs, 4)
    triplet_labels: Optional[torch.Tensor]


class DziriBERTASTEModel(nn.Module):
    """Joint span-based ASTE architecture with dual-channel pruning."""

    def __init__(
        self,
        encoder_name: str = "alger-ia/dziribert",
        max_span_width: int = 8,
        width_embedding_dim: int = 32,
        distance_embedding_dim: int = 32,
        max_distance_bucket: int = 64,
        mention_hidden_dim: int = 256,
        triplet_hidden_dim: int = 256,
        activation: str = "gelu",
        dropout: float = 0.2,
        pruning_ratio: float = 0.5,
        freeze_encoder: bool = False,
        pretrained_encoder_model: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.max_span_width = int(max_span_width)
        self.width_embedding_dim = int(width_embedding_dim)
        self.distance_embedding_dim = int(distance_embedding_dim)
        self.max_distance_bucket = int(max_distance_bucket)
        self.mention_hidden_dim = int(mention_hidden_dim)
        self.triplet_hidden_dim = int(triplet_hidden_dim)
        self.activation = activation
        self.dropout = float(dropout)
        self.pruning_ratio = float(pruning_ratio)
        self.freeze_encoder = bool(freeze_encoder)

        self.encoder_module = DziriBERTEncoder(
            model_name=encoder_name,
            freeze_encoder=freeze_encoder,
            pretrained_model=pretrained_encoder_model,
        )
        self.hidden_size = self.encoder_module.hidden_size

        self.span_builder = SpanRepresentationBuilder(
            hidden_size=self.hidden_size,
            max_span_width=self.max_span_width,
            width_embedding_dim=self.width_embedding_dim,
        )
        self.mention_head = MentionClassifier(
            span_dim=self.span_builder.span_dim,
            hidden_dim=self.mention_hidden_dim,
            dropout=self.dropout,
            activation=self.activation,
        )
        self.triplet_head = TripletClassifier(
            span_dim=self.span_builder.span_dim,
            distance_embedding_dim=self.distance_embedding_dim,
            max_distance_bucket=self.max_distance_bucket,
            hidden_dim=self.triplet_hidden_dim,
            dropout=self.dropout,
            activation=self.activation,
        )

    def get_model_hyperparams(self) -> Dict[str, Any]:
        return {
            "encoder_name": self.encoder_name,
            "hidden_size": self.hidden_size,
            "max_span_width": self.max_span_width,
            "width_embedding_dim": self.width_embedding_dim,
            "distance_embedding_dim": self.distance_embedding_dim,
            "max_distance_bucket": self.max_distance_bucket,
            "mention_hidden_dim": self.mention_hidden_dim,
            "triplet_hidden_dim": self.triplet_hidden_dim,
            "activation": self.activation,
            "dropout": self.dropout,
            "pruning_ratio": self.pruning_ratio,
            "freeze_encoder": self.freeze_encoder,
        }

    def encoder_parameters(self):
        return self.encoder_module.parameters()

    def head_parameters(self):
        params = []
        params.extend(self.span_builder.parameters())
        params.extend(self.mention_head.parameters())
        params.extend(self.triplet_head.parameters())
        return params

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_ids: torch.Tensor,
        word_counts: List[int],
        gold_target_spans_batch: Optional[List[List[Tuple[int, int]]]] = None,
        gold_opinion_spans_batch: Optional[List[List[Tuple[int, int]]]] = None,
        gold_triplets_batch: Optional[List[List[Triplet]]] = None,
        row_ids: Optional[List[str]] = None,
        inject_gold: bool = False,
        pruning_ratio_override: Optional[float] = None,
    ) -> List[SampleModelOutput]:
        """Run full encoder -> spans -> mention -> dual-channel pruning -> triplet forward pass."""
        z = self.pruning_ratio if pruning_ratio_override is None else float(pruning_ratio_override)

        word_reps_list = self.encoder_module(
            input_ids=input_ids,
            attention_mask=attention_mask,
            word_ids=word_ids,
            word_counts=word_counts,
            row_ids=row_ids,
        )

        outputs: List[SampleModelOutput] = []
        for b_idx, (word_reps, n_words) in enumerate(zip(word_reps_list, word_counts)):
            device = word_reps.device
            spans = enumerate_spans(n_words, self.max_span_width)
            span_reps = self.span_builder(word_reps, spans)

            mention_logits = self.mention_head(span_reps)
            mention_probs = (
                F.softmax(mention_logits, dim=-1)
                if mention_logits.size(0) > 0
                else mention_logits.new_zeros((0, 3))
            )

            gold_t = gold_target_spans_batch[b_idx] if gold_target_spans_batch is not None else None
            gold_o = gold_opinion_spans_batch[b_idx] if gold_opinion_spans_batch is not None else None
            gold_trip = gold_triplets_batch[b_idx] if gold_triplets_batch is not None else None

            mention_labels = (
                build_mention_labels(spans, gold_t or [], gold_o or [], device=device)
                if gold_t is not None and gold_o is not None
                else None
            )

            pruning_res = dual_channel_prune(
                mention_probs=mention_probs,
                spans=spans,
                n_words=n_words,
                pruning_ratio=z,
                inject_gold=inject_gold,
                gold_target_spans=gold_t,
                gold_opinion_spans=gold_o,
            )

            pair_indices, pair_spans, pair_distances = build_candidate_pairs(
                target_pool_indices=pruning_res.target_pool_indices,
                opinion_pool_indices=pruning_res.opinion_pool_indices,
                target_pool_spans=pruning_res.target_pool_spans,
                opinion_pool_spans=pruning_res.opinion_pool_spans,
            )

            triplet_logits = self.triplet_head(span_reps, pair_indices, pair_distances)
            triplet_probs = (
                F.softmax(triplet_logits, dim=-1)
                if triplet_logits.size(0) > 0
                else triplet_logits.new_zeros((0, 4))
            )

            triplet_labels = (
                build_pair_labels(pair_spans, gold_trip, device=device)
                if gold_trip is not None
                else None
            )

            outputs.append(
                SampleModelOutput(
                    spans=spans,
                    mention_logits=mention_logits,
                    mention_probs=mention_probs,
                    mention_labels=mention_labels,
                    pruning=pruning_res,
                    pair_indices=pair_indices,
                    pair_spans=pair_spans,
                    pair_distances=pair_distances,
                    triplet_logits=triplet_logits,
                    triplet_probs=triplet_probs,
                    triplet_labels=triplet_labels,
                )
            )
        return outputs

    def save_inference_artifact(
        self,
        save_dir: str | Path,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save inference-ready model weights and config metadata under best_model/."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out_dir / "model_weights.pt")
        payload = {
            "model_hyperparams": self.get_model_hyperparams(),
            "metadata": metadata or {},
        }
        save_json(payload, out_dir / "model_config.json")
        return out_dir

    @classmethod
    def load_from_inference_artifact(
        cls,
        model_dir: str | Path,
        map_location: str | torch.device = "cpu",
        pretrained_encoder_model: Optional[nn.Module] = None,
    ) -> "DziriBERTASTEModel":
        """Reconstruct a DziriBERTASTEModel from a saved best_model/ directory."""
        import json

        d = Path(model_dir)
        with (d / "model_config.json").open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        hp = payload["model_hyperparams"]
        model = cls(
            encoder_name=hp["encoder_name"],
            max_span_width=hp["max_span_width"],
            width_embedding_dim=hp["width_embedding_dim"],
            distance_embedding_dim=hp["distance_embedding_dim"],
            max_distance_bucket=hp["max_distance_bucket"],
            mention_hidden_dim=hp["mention_hidden_dim"],
            triplet_hidden_dim=hp["triplet_hidden_dim"],
            activation=hp["activation"],
            dropout=hp["dropout"],
            pruning_ratio=hp["pruning_ratio"],
            freeze_encoder=hp.get("freeze_encoder", False),
            pretrained_encoder_model=pretrained_encoder_model,
        )
        state = torch.load(d / "model_weights.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state)
        return model
