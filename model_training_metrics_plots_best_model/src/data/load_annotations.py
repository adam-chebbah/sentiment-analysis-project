"""Safe CSV loading and Python-literal annotation parsing for ASTE data.

Adheres strictly to the annotation policy:
- Uses pandas.read_csv (proper CSV quoting; never manually strips quotes).
- Parses annotations with ast.literal_eval (never eval).
- Uses zero-based inclusive word indices over exact comment_text.split().
- Never mutates or normalizes raw comment_text or annotation strings.
- Keeps missing metadata values as actual missing values (NaN/None), never "nan".
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.utils import REQUIRED_CSV_COLUMNS, VALID_SENTIMENTS, is_missing_value


@dataclass(frozen=True)
class Triplet:
    """Canonical representation of a single ASTE triplet using inclusive word indices."""

    target_positions: Tuple[int, ...]
    opinion_positions: Tuple[int, ...]
    sentiment: str

    @property
    def target_span(self) -> Tuple[int, int]:
        return (min(self.target_positions), max(self.target_positions))

    @property
    def opinion_span(self) -> Tuple[int, int]:
        return (min(self.opinion_positions), max(self.opinion_positions))

    def is_target_contiguous(self) -> bool:
        s, e = self.target_span
        return sorted(self.target_positions) == list(range(s, e + 1))

    def is_opinion_contiguous(self) -> bool:
        s, e = self.opinion_span
        return sorted(self.opinion_positions) == list(range(s, e + 1))

    def to_raw_tuple(self) -> Tuple[List[int], List[int], str]:
        return (list(self.target_positions), list(self.opinion_positions), self.sentiment)

    def to_text_dict(self, words: List[str]) -> Dict[str, Any]:
        t_start, t_end = self.target_span
        o_start, o_end = self.opinion_span
        return {
            "target_positions": list(self.target_positions),
            "opinion_positions": list(self.opinion_positions),
            "target_span": [t_start, t_end],
            "opinion_span": [o_start, o_end],
            "target_text": " ".join(words[i] for i in self.target_positions)
            if all(0 <= i < len(words) for i in self.target_positions)
            else "",
            "opinion_text": " ".join(words[i] for i in self.opinion_positions)
            if all(0 <= i < len(words) for i in self.opinion_positions)
            else "",
            "sentiment": self.sentiment,
        }


@dataclass
class AnnotationParseResult:
    """Result of parsing and structurally validating one row's annotation."""

    is_valid: bool
    triplets: List[Triplet] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def load_raw_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load the annotation CSV with proper CSV quoting and preserved missing values.

    Does not convert missing metadata to literal strings like "nan".
    Keeps comment_id, post_id, post_url, topic, comment_text, annotation exact.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {path}")

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={
            "comment_id": "string",
            "comment_text": "string",
            "annotation": "string",
            "post_id": "string",
            "post_url": "string",
            "topic": "string",
        },
        keep_default_na=True,
        na_values=["", "NULL", "null", "NaN", "nan", "None", "NONE", "N/A", "n/a"],
    )

    missing_cols = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"CSV {path} is missing required columns: {missing_cols}. Found: {list(df.columns)}"
        )

    return df


def _is_strict_int(val: Any) -> bool:
    """Return True if val is an int and not a bool."""
    return isinstance(val, int) and not isinstance(val, bool)


def parse_annotation(
    raw_annotation: Any,
    comment_text: Any,
) -> AnnotationParseResult:
    """Safely parse an annotation literal and validate against comment_text.split().

    Never uses eval; never silently drops or repairs malformed entries.
    """
    errors: List[str] = []
    warnings: List[str] = []

    if is_missing_value(raw_annotation):
        return AnnotationParseResult(
            is_valid=False,
            errors=["Missing/empty annotation field"],
        )

    if not isinstance(raw_annotation, str):
        raw_str = str(raw_annotation)
    else:
        raw_str = raw_annotation

    try:
        parsed = ast.literal_eval(raw_str)
    except (SyntaxError, ValueError) as exc:
        return AnnotationParseResult(
            is_valid=False,
            errors=[f"Malformed annotation literal: {exc}"],
        )

    if not isinstance(parsed, list):
        return AnnotationParseResult(
            is_valid=False,
            errors=[f"Annotation must be a list of tuples, got {type(parsed).__name__}"],
        )

    # Empty list means completed annotation with no valid ASTE triplets.
    if len(parsed) == 0:
        return AnnotationParseResult(is_valid=True, triplets=[], errors=[], warnings=[])

    if is_missing_value(comment_text):
        return AnnotationParseResult(
            is_valid=False,
            errors=["Non-empty annotation on missing/empty comment_text"],
        )

    words = str(comment_text).split()
    n_words = len(words)
    triplets: List[Triplet] = []

    for idx, item in enumerate(parsed):
        if not isinstance(item, tuple) or len(item) != 3:
            errors.append(
                f"Item {idx}: must be a 3-tuple (target_positions, opinion_positions, sentiment), got {item!r}"
            )
            continue

        t_pos, o_pos, sentiment = item

        if not isinstance(t_pos, list) or len(t_pos) == 0:
            errors.append(f"Item {idx}: target_positions must be a non-empty list, got {t_pos!r}")
            continue
        if not isinstance(o_pos, list) or len(o_pos) == 0:
            errors.append(f"Item {idx}: opinion_positions must be a non-empty list, got {o_pos!r}")
            continue

        if not all(_is_strict_int(p) for p in t_pos):
            errors.append(f"Item {idx}: target_positions must contain only ints, got {t_pos!r}")
            continue
        if not all(_is_strict_int(p) for p in o_pos):
            errors.append(f"Item {idx}: opinion_positions must contain only ints, got {o_pos!r}")
            continue

        if not isinstance(sentiment, str) or sentiment not in VALID_SENTIMENTS:
            errors.append(
                f"Item {idx}: sentiment must be one of {VALID_SENTIMENTS}, got {sentiment!r}"
            )
            continue

        oob_target = [p for p in t_pos if p < 0 or p >= n_words]
        oob_opinion = [p for p in o_pos if p < 0 or p >= n_words]
        if oob_target:
            errors.append(
                f"Item {idx}: target_positions out of bounds {oob_target} for n_words={n_words}"
            )
            continue
        if oob_opinion:
            errors.append(
                f"Item {idx}: opinion_positions out of bounds {oob_opinion} for n_words={n_words}"
            )
            continue

        triplet = Triplet(
            target_positions=tuple(t_pos),
            opinion_positions=tuple(o_pos),
            sentiment=sentiment,
        )
        if not triplet.is_target_contiguous():
            warnings.append(
                f"Item {idx}: non-contiguous target_positions {t_pos} (envelope {triplet.target_span})"
            )
        if not triplet.is_opinion_contiguous():
            warnings.append(
                f"Item {idx}: non-contiguous opinion_positions {o_pos} (envelope {triplet.opinion_span})"
            )
        triplets.append(triplet)

    # Flag conflicting duplicate span pairs or identical target/opinion spans
    seen_target_spans = {t.target_span for t in triplets}
    seen_opinion_spans = {t.opinion_span for t in triplets}
    overlap = seen_target_spans.intersection(seen_opinion_spans)
    if overlap:
        warnings.append(
            f"Span(s) appear as both Target and Opinion in same comment: {sorted(overlap)}"
        )

    is_valid = len(errors) == 0
    return AnnotationParseResult(
        is_valid=is_valid,
        triplets=triplets if is_valid else [],
        errors=errors,
        warnings=warnings,
    )


def format_triplets_for_csv(triplets: List[Triplet]) -> str:
    """Serialize a list of Triplets to the canonical Python-literal string."""
    return repr([t.to_raw_tuple() for t in triplets])


def parse_dataframe_annotations(df: pd.DataFrame) -> List[AnnotationParseResult]:
    """Parse annotations for every row in a DataFrame."""
    results: List[AnnotationParseResult] = []
    for _, row in df.iterrows():
        results.append(parse_annotation(row["annotation"], row["comment_text"]))
    return results


def normalize_topic(val: Any, missing_label: str = "Missing topic") -> str:
    """Map missing/null/NaN/empty topic values to a single shared category."""
    if is_missing_value(val):
        return missing_label
    return str(val).strip()
