"""PyTorch Dataset and dynamic-padding collate function for ASTE."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.load_annotations import (
    Triplet,
    load_raw_csv,
    normalize_topic,
    parse_annotation,
)
from src.utils import is_missing_value

logger = logging.getLogger("aste.dataset")


@dataclass
class ASTESample:
    """Single tokenized comment aligned to whitespace-separated word indices."""

    row_index: int
    row_id: str
    comment_id: Optional[str]
    comment_text: str
    words: List[str]
    input_ids: List[int]
    attention_mask: List[int]
    word_ids: List[Optional[int]]  # length == len(input_ids); None for [CLS]/[SEP]/[PAD]
    triplets: List[Triplet]
    gold_target_spans: List[Tuple[int, int]]
    gold_opinion_spans: List[Tuple[int, int]]
    topic: str
    annotation_valid: bool


def _stable_row_id(row_index: int, comment_id: Any) -> str:
    if not is_missing_value(comment_id):
        return f"cid_{str(comment_id).strip()}"
    return f"row_{row_index:04d}"


def tokenize_and_align_words(
    words: List[str],
    tokenizer: Any,
    max_subword_length: int,
    triplets: Optional[List[Triplet]] = None,
    row_id: str = "",
) -> Tuple[List[int], List[int], List[Optional[int]]]:
    """Tokenize pre-split whitespace words and return word_ids aligned to subwords.

    Raises a warning if any word has no mapped subword token or if a gold annotation
    word index would be truncated.
    """
    if len(words) == 0:
        cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 0
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 0
        return [cls_id, sep_id], [1, 1], [None, None]

    # Check if truncation would cut off any gold annotation before truncating
    encoded_full = tokenizer(
        words,
        is_split_into_words=True,
        add_special_tokens=True,
        truncation=False,
    )
    full_len = len(encoded_full["input_ids"])

    if full_len > max_subword_length:
        encoded = tokenizer(
            words,
            is_split_into_words=True,
            add_special_tokens=True,
            truncation=True,
            max_length=max_subword_length,
        )
        word_ids = encoded.word_ids()
        retained_words = {wid for wid in word_ids if wid is not None}
        if triplets:
            lost = []
            for t in triplets:
                for p in t.target_positions + t.opinion_positions:
                    if p not in retained_words:
                        lost.append(p)
            if lost:
                raise ValueError(
                    f"[{row_id}] Truncating to max_subword_length={max_subword_length} "
                    f"(actual={full_len}) would silently drop gold word index(es) {sorted(set(lost))}. "
                    f"Increase model.max_subword_length in config.yaml."
                )
        logger.warning(
            "[%s] Comment truncated from %d to %d subwords (no gold spans lost).",
            row_id,
            full_len,
            max_subword_length,
        )
    else:
        encoded = encoded_full
        word_ids = encoded.word_ids()

    # Verify every retained word index has at least one subword token
    present_word_ids = {wid for wid in word_ids if wid is not None}
    n_expected = len(words) if full_len <= max_subword_length else (max(present_word_ids) + 1 if present_word_ids else 0)
    missing_words = [i for i in range(n_expected) if i not in present_word_ids]
    if missing_words:
        logger.warning(
            "[%s] Data-alignment warning: word index(es) %s produced no subword tokens: %s",
            row_id,
            missing_words,
            [words[i] for i in missing_words if i < len(words)],
        )

    return list(encoded["input_ids"]), list(encoded["attention_mask"]), list(word_ids)


class ASTEDataset(Dataset):
    """PyTorch Dataset backed by a split CSV (train.csv / validation.csv / test.csv)."""

    def __init__(
        self,
        csv_path: str | Path,
        tokenizer: Any,
        max_subword_length: int = 256,
        missing_topic_label: str = "Missing topic",
        allow_invalid_annotations: bool = False,
        df: Optional[pd.DataFrame] = None,
    ) -> None:
        self.csv_path = Path(csv_path) if csv_path is not None else None
        self.tokenizer = tokenizer
        self.max_subword_length = int(max_subword_length)
        self.missing_topic_label = missing_topic_label
        self.samples: List[ASTESample] = []

        data = df if df is not None else load_raw_csv(self.csv_path)

        for idx, (_, row) in enumerate(data.iterrows()):
            rid = _stable_row_id(idx, row["comment_id"])
            cid = None if is_missing_value(row["comment_id"]) else str(row["comment_id"])
            text = "" if is_missing_value(row["comment_text"]) else str(row["comment_text"])
            words = text.split()
            topic = normalize_topic(row["topic"], missing_label=missing_topic_label)

            res = parse_annotation(row["annotation"], row["comment_text"])
            if not res.is_valid and not allow_invalid_annotations:
                raise ValueError(
                    f"Invalid annotation at row {idx} ({rid}): {res.errors}. "
                    "Fix or inspect data_quality_issues.csv before training."
                )

            triplets = res.triplets if res.is_valid else []
            input_ids, attention_mask, word_ids = tokenize_and_align_words(
                words=words,
                tokenizer=tokenizer,
                max_subword_length=self.max_subword_length,
                triplets=triplets,
                row_id=rid,
            )

            # Deduplicated gold target and opinion span envelopes (inclusive word indices)
            gold_t_spans = sorted({t.target_span for t in triplets})
            gold_o_spans = sorted({t.opinion_span for t in triplets})

            # Warn if same span appears as both target and opinion
            overlap = set(gold_t_spans).intersection(gold_o_spans)
            if overlap:
                logger.warning(
                    "[%s] Overlapping gold target/opinion span(s) %s under mutually exclusive "
                    "single mention-type labeling.",
                    rid,
                    sorted(overlap),
                )

            self.samples.append(
                ASTESample(
                    row_index=idx,
                    row_id=rid,
                    comment_id=cid,
                    comment_text=text,
                    words=words,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    word_ids=word_ids,
                    triplets=triplets,
                    gold_target_spans=gold_t_spans,
                    gold_opinion_spans=gold_o_spans,
                    topic=topic,
                    annotation_valid=res.is_valid,
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> ASTESample:
        return self.samples[idx]


def make_aste_collate_fn(pad_token_id: int):
    """Return a dynamic-padding collate function for a batch of ASTESample objects."""

    def collate_fn(batch: List[ASTESample]) -> Dict[str, Any]:
        max_len = max(len(s.input_ids) for s in batch)
        input_ids_batch: List[List[int]] = []
        attention_mask_batch: List[List[int]] = []
        word_ids_batch: List[List[int]] = []
        word_counts_batch: List[int] = []

        for s in batch:
            pad_len = max_len - len(s.input_ids)
            input_ids_batch.append(s.input_ids + [pad_token_id] * pad_len)
            attention_mask_batch.append(s.attention_mask + [0] * pad_len)
            # Use -1 sentinel for [CLS], [SEP], and [PAD] tokens
            wids = [w if w is not None else -1 for w in s.word_ids] + [-1] * pad_len
            word_ids_batch.append(wids)
            # Use retained word count after truncation so truncated tail words aren't flagged as missing
            retained = [w for w in s.word_ids if w is not None]
            word_counts_batch.append((max(retained) + 1) if retained else 0)

        return {
            "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long),
            "word_ids": torch.tensor(word_ids_batch, dtype=torch.long),
            "word_counts": word_counts_batch,
            "samples": batch,
        }

    return collate_fn
