"""Inference pipeline for extracting exact (target, opinion, sentiment) triplets from raw comments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

from src.data.dataset import tokenize_and_align_words
from src.evaluation.metrics import decode_triplets_from_output
from src.models.aste_model import DziriBERTASTEModel
from src.utils import format_span_text, resolve_device_and_precision


def _word_char_offsets(text: str, words: List[str]) -> List[Tuple[int, int]]:
    """Map each whitespace-separated word back to its exact [start, end) char offsets."""
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    for w in words:
        start = text.find(w, cursor)
        if start == -1:
            offsets.append((cursor, cursor))
        else:
            end = start + len(w)
            offsets.append((start, end))
            cursor = end
    return offsets


@torch.no_grad()
def predict_comment(
    comment_text: str,
    model: DziriBERTASTEModel,
    tokenizer: Any,
    max_subword_length: int = 256,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """Extract ASTE triplets from one raw comment without altering its text.

    Returns a list of dicts containing exact target/opinion strings, word spans,
    character offsets, and sentiment ('Pos', 'Neg', or 'Neu'). 'Invalid' pairs are omitted.
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    if not comment_text or not comment_text.strip():
        return []

    words = comment_text.split()
    char_offsets = _word_char_offsets(comment_text, words)
    input_ids, attention_mask, word_ids = tokenize_and_align_words(
        words=words,
        tokenizer=tokenizer,
        max_subword_length=max_subword_length,
        triplets=None,
        row_id="inference",
    )

    input_ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
    attn_mask_t = torch.tensor([attention_mask], dtype=torch.long, device=device)
    word_ids_t = torch.tensor([[w if w is not None else -1 for w in word_ids]], dtype=torch.long, device=device)

    outputs = model(
        input_ids=input_ids_t,
        attention_mask=attn_mask_t,
        word_ids=word_ids_t,
        word_counts=[len(words)],
        row_ids=["inference"],
        inject_gold=False,  # Strictly disabled during inference
    )
    out = outputs[0]
    p_probs = out.triplet_probs.float().cpu().numpy() if out.triplet_logits.size(0) > 0 else np.zeros((0, 4))
    triplets = decode_triplets_from_output(out.pair_spans, p_probs)

    results: List[Dict[str, Any]] = []
    for t in triplets:
        t_start, t_end = t.target_span
        o_start, o_end = t.opinion_span
        t_c_start, t_c_end = char_offsets[t_start][0], char_offsets[t_end][1]
        o_c_start, o_c_end = char_offsets[o_start][0], char_offsets[o_end][1]

        results.append(
            {
                "target": comment_text[t_c_start:t_c_end] if t_c_end > t_c_start else format_span_text(words, t_start, t_end),
                "opinion": comment_text[o_c_start:o_c_end] if o_c_end > o_c_start else format_span_text(words, o_start, o_end),
                "sentiment": t.sentiment,
                "target_positions": list(t.target_positions),
                "opinion_positions": list(t.opinion_positions),
                "target_char_span": [t_c_start, t_c_end],
                "opinion_char_span": [o_c_start, o_c_end],
            }
        )
    return results


def load_predictor(
    model_dir: str | Path = "aste_outputs/best_model",
    fp16: bool = False,
) -> Tuple[DziriBERTASTEModel, Any, torch.device, int]:
    """Load the best saved inference model and its tokenizer."""
    d = Path(model_dir)
    device, _, _ = resolve_device_and_precision(fp16_requested=fp16)
    with (d / "model_config.json").open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    tok_name = payload.get("metadata", {}).get("tokenizer_name") or payload["model_hyperparams"]["encoder_name"]
    max_len = int(payload.get("metadata", {}).get("max_subword_length", 256))
    tok_dir = d / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.is_dir() else tok_name, use_fast=True)
    model = DziriBERTASTEModel.load_from_inference_artifact(d, map_location=device)
    model.to(device)
    model.eval()
    return model, tokenizer, device, max_len


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ASTE inference on a raw comment.")
    parser.add_argument("--model-dir", type=str, default="aste_outputs/best_model")
    parser.add_argument("--text", type=str, required=True, help="Raw comment text")
    parser.add_argument("--max-length", type=int, default=None)
    args = parser.parse_args()

    model, tokenizer, device, default_max_len = load_predictor(args.model_dir)
    preds = predict_comment(
        comment_text=args.text,
        model=model,
        tokenizer=tokenizer,
        max_subword_length=args.max_length or default_max_len,
        device=device,
    )
    print(json.dumps({"comment": args.text, "triplets": preds}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
