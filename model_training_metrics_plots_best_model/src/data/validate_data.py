"""Minimal structural data-quality validation for full_comments.csv.

Checks performed (without silently removing or mutating rows):
1. Empty or whitespace-only comment_text.
2. Exact duplicate comments.
3. Conflicting annotations among duplicate comments.
4. Malformed annotation strings or invalid token indices (plus non-contiguous /
   overlapping target-opinion span warnings).
5. Missing topic values (retained and mapped to 'Missing topic' for splitting).
6. Comments exceeding the configured maximum subword sequence length (and whether
   any gold target/opinion word position would be truncated).

Outputs:
- data/processed/validated_comments.csv (derived file; raw CSV untouched)
- data/processed/data_quality_report.json
- data/processed/data_quality_issues.csv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.data.load_annotations import (
    AnnotationParseResult,
    load_raw_csv,
    normalize_topic,
    parse_annotation,
)
from src.utils import is_missing_value, load_config, save_json, setup_logging


def _stable_row_id(row_index: int, comment_id: Any) -> str:
    """Create a stable row identifier while preserving original comment_id intact."""
    if not is_missing_value(comment_id):
        return f"cid_{str(comment_id).strip()}"
    return f"row_{row_index:04d}"


def check_subword_lengths(
    df: pd.DataFrame,
    parse_results: List[AnnotationParseResult],
    tokenizer: Any,
    max_subword_length: int,
) -> Tuple[List[int], List[bool], List[bool], List[Dict[str, Any]]]:
    """Measure subword sequence length for each comment and check gold truncation."""
    subword_lens: List[int] = []
    exceeds_max: List[bool] = []
    truncates_gold: List[bool] = []
    length_issues: List[Dict[str, Any]] = []

    for row_idx, (_, row) in enumerate(df.iterrows()):
        text = "" if is_missing_value(row["comment_text"]) else str(row["comment_text"])
        words = text.split()
        if len(words) == 0:
            subword_lens.append(2)  # [CLS], [SEP]
            exceeds_max.append(False)
            truncates_gold.append(False)
            continue

        encoded = tokenizer(
            words,
            is_split_into_words=True,
            add_special_tokens=True,
            truncation=False,
        )
        n_subwords = len(encoded["input_ids"])
        subword_lens.append(n_subwords)

        is_too_long = n_subwords > max_subword_length
        exceeds_max.append(is_too_long)

        # Check whether any annotated gold word index falls beyond the truncated window
        gold_lost = False
        if is_too_long and parse_results[row_idx].is_valid and parse_results[row_idx].triplets:
            # Reserve [CLS] and [SEP], so max content subwords = max_subword_length - 2
            encoded_trunc = tokenizer(
                words,
                is_split_into_words=True,
                add_special_tokens=True,
                truncation=True,
                max_length=max_subword_length,
            )
            retained_word_ids = {wid for wid in encoded_trunc.word_ids() if wid is not None}
            for t in parse_results[row_idx].triplets:
                for pos in t.target_positions + t.opinion_positions:
                    if pos not in retained_word_ids:
                        gold_lost = True
                        break
                if gold_lost:
                    break

        truncates_gold.append(gold_lost)
        if is_too_long:
            length_issues.append(
                {
                    "row_index": row_idx,
                    "row_id": _stable_row_id(row_idx, row["comment_id"]),
                    "comment_id": None if is_missing_value(row["comment_id"]) else str(row["comment_id"]),
                    "issue_type": "exceeds_max_subword_length_gold_lost"
                    if gold_lost
                    else "exceeds_max_subword_length",
                    "severity": "error" if gold_lost else "warning",
                    "detail": (
                        f"subword_length={n_subwords} > max_subword_length={max_subword_length}; "
                        f"truncates_gold={gold_lost}"
                    ),
                }
            )

    return subword_lens, exceeds_max, truncates_gold, length_issues


def validate_dataset(
    cfg: Dict[str, Any],
    tokenizer: Optional[Any] = None,
    skip_tokenizer: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """Run all minimal structural data-quality checks and write derived artifacts."""
    logger = setup_logging("aste.validate", level=cfg.get("logging", {}).get("level", "INFO"))
    paths = cfg["paths"]
    raw_csv = Path(paths["raw_csv"])
    missing_label = cfg["split"].get("missing_topic_label", "Missing topic")
    max_subword_length = int(cfg["model"]["max_subword_length"])

    logger.info("Loading raw CSV from %s (read-only)", raw_csv)
    df = load_raw_csv(raw_csv)
    n_rows = len(df)
    logger.info("Loaded %d rows and columns %s", n_rows, list(df.columns))

    issues: List[Dict[str, Any]] = []
    parse_results: List[AnnotationParseResult] = []
    row_ids: List[str] = []
    is_empty_flags: List[bool] = []
    is_missing_topic_flags: List[bool] = []
    normalized_topics: List[str] = []
    word_counts: List[int] = []
    n_triplets_list: List[int] = []
    has_triplet_list: List[int] = []
    annotation_valid_list: List[bool] = []
    annotation_error_list: List[str] = []
    annotation_warning_list: List[str] = []

    text_to_rows: Dict[str, List[int]] = defaultdict(list)

    for idx, (_, row) in enumerate(df.iterrows()):
        rid = _stable_row_id(idx, row["comment_id"])
        row_ids.append(rid)
        cid_val = None if is_missing_value(row["comment_id"]) else str(row["comment_id"])

        # 1. Empty or whitespace-only comment_text
        empty_comment = is_missing_value(row["comment_text"])
        is_empty_flags.append(empty_comment)
        if empty_comment:
            issues.append(
                {
                    "row_index": idx,
                    "row_id": rid,
                    "comment_id": cid_val,
                    "issue_type": "empty_comment_text",
                    "severity": "error",
                    "detail": "comment_text is null, empty, or whitespace-only",
                }
            )
            text_key = ""
            word_counts.append(0)
        else:
            text_key = str(row["comment_text"])
            word_counts.append(len(text_key.split()))
            text_to_rows[text_key].append(idx)

        # 4. Annotation parsing & structural validation
        res = parse_annotation(row["annotation"], row["comment_text"])
        parse_results.append(res)
        annotation_valid_list.append(res.is_valid)
        annotation_error_list.append("; ".join(res.errors))
        annotation_warning_list.append("; ".join(res.warnings))

        if not res.is_valid:
            for err in res.errors:
                issues.append(
                    {
                        "row_index": idx,
                        "row_id": rid,
                        "comment_id": cid_val,
                        "issue_type": "invalid_annotation",
                        "severity": "error",
                        "detail": err,
                    }
                )
        for warn in res.warnings:
            issues.append(
                {
                    "row_index": idx,
                    "row_id": rid,
                    "comment_id": cid_val,
                    "issue_type": "annotation_warning",
                    "severity": "warning",
                    "detail": warn,
                }
            )

        n_trip = len(res.triplets) if res.is_valid else 0
        n_triplets_list.append(n_trip)
        has_triplet_list.append(1 if n_trip > 0 else 0)

        # 5. Missing topic values (retained, grouped into single Missing topic category)
        miss_topic = is_missing_value(row["topic"])
        is_missing_topic_flags.append(miss_topic)
        normalized_topics.append(normalize_topic(row["topic"], missing_label=missing_label))
        if miss_topic:
            issues.append(
                {
                    "row_index": idx,
                    "row_id": rid,
                    "comment_id": cid_val,
                    "issue_type": "missing_topic",
                    "severity": "info",
                    "detail": f"Missing topic retained and assigned to '{missing_label}' for splitting",
                }
            )

    # 2 & 3. Exact duplicate comments and conflicting annotations among duplicates
    duplicate_groups = {t: idxs for t, idxs in text_to_rows.items() if len(idxs) > 1}
    duplicate_row_indices = set()
    conflicting_dup_row_indices = set()
    conflicting_dup_groups = 0

    for text_key, idxs in duplicate_groups.items():
        anns = {
            "" if is_missing_value(df.iloc[i]["annotation"]) else str(df.iloc[i]["annotation"]).strip()
            for i in idxs
        }
        is_conflict = len(anns) > 1
        if is_conflict:
            conflicting_dup_groups += 1
        for i in idxs:
            duplicate_row_indices.add(i)
            cid_val = None if is_missing_value(df.iloc[i]["comment_id"]) else str(df.iloc[i]["comment_id"])
            issues.append(
                {
                    "row_index": i,
                    "row_id": row_ids[i],
                    "comment_id": cid_val,
                    "issue_type": "duplicate_comment_conflicting_annotation"
                    if is_conflict
                    else "duplicate_comment_exact",
                    "severity": "error" if is_conflict else "warning",
                    "detail": f"Exact duplicate group of size {len(idxs)} at rows {idxs}; "
                    f"unique_annotations={len(anns)}",
                }
            )
            if is_conflict:
                conflicting_dup_row_indices.add(i)

    # 6. Subword sequence length check (if tokenizer available / not skipped)
    subword_lens: List[Optional[int]] = [None] * n_rows
    exceeds_max: List[Optional[bool]] = [None] * n_rows
    truncates_gold: List[Optional[bool]] = [None] * n_rows

    if not skip_tokenizer:
        if tokenizer is None:
            try:
                from transformers import AutoTokenizer

                tok_name = cfg["model"]["tokenizer_name"]
                logger.info("Loading tokenizer %s for sequence-length check", tok_name)
                tokenizer = AutoTokenizer.from_pretrained(
                    tok_name,
                    use_fast=bool(cfg["model"].get("use_fast_tokenizer", True)),
                )
            except Exception as exc:
                logger.warning(
                    "Could not load tokenizer for length check (%s). Re-run when online or pass tokenizer.",
                    exc,
                )
        if tokenizer is not None:
            sl, ex, tg, len_issues = check_subword_lengths(
                df, parse_results, tokenizer, max_subword_length
            )
            subword_lens = sl
            exceeds_max = ex
            truncates_gold = tg
            issues.extend(len_issues)

    # Build derived validated DataFrame (original columns untouched!)
    validated_df = df.copy()
    validated_df["row_index"] = list(range(n_rows))
    validated_df["row_id"] = row_ids
    validated_df["is_empty_comment"] = is_empty_flags
    validated_df["is_duplicate_comment"] = [i in duplicate_row_indices for i in range(n_rows)]
    validated_df["is_conflicting_duplicate"] = [i in conflicting_dup_row_indices for i in range(n_rows)]
    validated_df["annotation_valid"] = annotation_valid_list
    validated_df["annotation_errors"] = annotation_error_list
    validated_df["annotation_warnings"] = annotation_warning_list
    validated_df["is_missing_topic"] = is_missing_topic_flags
    validated_df["topic_stratum"] = normalized_topics
    validated_df["word_count"] = word_counts
    validated_df["n_triplets"] = n_triplets_list
    validated_df["has_triplet"] = has_triplet_list
    validated_df["subword_length"] = subword_lens
    validated_df["exceeds_max_subword_length"] = exceeds_max
    validated_df["truncates_gold_annotation"] = truncates_gold

    # Build sentiment and span counts summary
    sentiment_counts = {"Pos": 0, "Neg": 0, "Neu": 0}
    total_triplets = 0
    non_contiguous_count = 0
    overlapping_target_opinion_comments = 0
    for res in parse_results:
        if res.is_valid:
            for t in res.triplets:
                sentiment_counts[t.sentiment] += 1
                total_triplets += 1
                if not t.is_target_contiguous() or not t.is_opinion_contiguous():
                    non_contiguous_count += 1
            if any("both Target and Opinion" in w for w in res.warnings):
                overlapping_target_opinion_comments += 1

    # Check rows with exceeding length
    n_exceeds = sum(1 for x in exceeds_max if x is True)
    n_trunc_gold = sum(1 for x in truncates_gold if x is True)
    valid_subword_lens = [x for x in subword_lens if x is not None]

    report: Dict[str, Any] = {
        "raw_csv": str(raw_csv),
        "total_rows": n_rows,
        "empty_comment_rows": sum(is_empty_flags),
        "exact_duplicate_groups": len(duplicate_groups),
        "exact_duplicate_rows": len(duplicate_row_indices),
        "conflicting_duplicate_groups": conflicting_dup_groups,
        "conflicting_duplicate_rows": len(conflicting_dup_row_indices),
        "invalid_annotation_rows": sum(1 for v in annotation_valid_list if not v),
        "invalid_annotation_row_ids": [
            row_ids[i] for i, v in enumerate(annotation_valid_list) if not v
        ],
        "non_contiguous_triplets": non_contiguous_count,
        "comments_with_same_span_target_and_opinion": overlapping_target_opinion_comments,
        "missing_topic_rows": sum(is_missing_topic_flags),
        "missing_comment_id_rows": int(df["comment_id"].isna().sum()),
        "missing_post_id_rows": int(df["post_id"].isna().sum()),
        "missing_post_url_rows": int(df["post_url"].isna().sum()),
        "missing_topic_label": missing_label,
        "comments_with_triplets": sum(has_triplet_list),
        "comments_without_triplets": n_rows - sum(has_triplet_list),
        "total_triplets": total_triplets,
        "triplet_sentiment_counts": sentiment_counts,
        "max_subword_length_checked": max_subword_length if valid_subword_lens else None,
        "subword_length_stats": (
            {
                "min": min(valid_subword_lens),
                "median": float(pd.Series(valid_subword_lens).median()),
                "p95": float(pd.Series(valid_subword_lens).quantile(0.95)),
                "p99": float(pd.Series(valid_subword_lens).quantile(0.99)),
                "max": max(valid_subword_lens),
            }
            if valid_subword_lens
            else None
        ),
        "rows_exceeding_max_subword_length": n_exceeds if valid_subword_lens else None,
        "rows_truncating_gold_annotations": n_trunc_gold if valid_subword_lens else None,
        "rows_removed_silently": 0,
        "topic_counts": validated_df["topic_stratum"].value_counts().to_dict(),
    }

    issues_df = pd.DataFrame(
        issues,
        columns=["row_index", "row_id", "comment_id", "issue_type", "severity", "detail"],
    )

    # Save derived artifacts (never modifying raw_csv)
    validated_path = Path(paths["validated_csv"])
    report_json_path = Path(paths["data_quality_report_json"])
    report_csv_path = Path(paths["data_quality_report_csv"])
    validated_path.parent.mkdir(parents=True, exist_ok=True)

    validated_df.to_csv(validated_path, index=False, encoding="utf-8-sig")
    save_json(report, report_json_path)
    issues_df.to_csv(report_csv_path, index=False, encoding="utf-8-sig")

    logger.info("Saved validated dataset to %s", validated_path)
    logger.info("Saved data quality report to %s", report_json_path)
    logger.info("Saved data quality issues (%d entries) to %s", len(issues_df), report_csv_path)
    logger.info(
        "Summary: rows=%d | with_triplet=%d | without_triplet=%d | total_triplets=%d | "
        "invalid_annotations=%d | duplicate_groups=%d (conflicting=%d) | missing_topic=%d",
        report["total_rows"],
        report["comments_with_triplets"],
        report["comments_without_triplets"],
        report["total_triplets"],
        report["invalid_annotation_rows"],
        report["exact_duplicate_groups"],
        report["conflicting_duplicate_groups"],
        report["missing_topic_rows"],
    )
    if valid_subword_lens:
        logger.info(
            "Subword length check (max=%d): max_observed=%d | exceeds=%d | truncates_gold=%d",
            max_subword_length,
            report["subword_length_stats"]["max"],
            n_exceeds,
            n_trunc_gold,
        )

    return validated_df, report, issues_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate full_comments.csv without modifying it.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--raw-csv", type=str, default=None, help="Override raw input CSV path")
    parser.add_argument(
        "--skip-tokenizer",
        action="store_true",
        help="Skip DziriBERT tokenizer subword length check",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.raw_csv:
        cfg["paths"]["raw_csv"] = args.raw_csv
    validate_dataset(cfg, skip_tokenizer=args.skip_tokenizer)


if __name__ == "__main__":
    main()
