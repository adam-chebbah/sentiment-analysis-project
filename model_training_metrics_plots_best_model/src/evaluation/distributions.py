"""Candidate class distributions (W/z-dependent) and topic/sentiment EDA tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.data.load_annotations import load_raw_csv, normalize_topic, parse_annotation
from src.utils import MENTION_CLASSES, TRIPLET_CLASSES, VALID_SENTIMENTS


def build_distribution_rows(
    counts: Dict[str, int],
    class_order: List[str],
    meta: Dict[str, Any],
    distribution_kind: str = "gold_candidates",
) -> List[Dict[str, Any]]:
    """Build tidy rows with count and percentage for each class."""
    total = sum(counts.get(c, 0) for c in class_order)
    rows: List[Dict[str, Any]] = []
    for c in class_order:
        cnt = int(counts.get(c, 0))
        pct = round(100.0 * cnt / total, 4) if total > 0 else 0.0
        row = dict(meta)
        row["distribution_kind"] = distribution_kind
        row["class"] = c
        row["count"] = cnt
        row["percentage"] = pct
        row["total_candidates"] = int(total)
        rows.append(row)
    return rows


def compute_topic_eda_tables(
    csv_path: str | Path,
    missing_topic_label: str = "Missing topic",
) -> Dict[str, pd.DataFrame]:
    """Compute topic comment counts and topic × sentiment triplet counts.

    Topics are ordered identically in both tables by descending number of comments,
    keeping missing topic values grouped under `missing_topic_label`.
    """
    df = load_raw_csv(csv_path)

    comment_counts: Dict[str, int] = {}
    triplet_sent_counts: Dict[str, Dict[str, int]] = {}

    for _, row in df.iterrows():
        topic = normalize_topic(row["topic"], missing_label=missing_topic_label)
        comment_counts[topic] = comment_counts.get(topic, 0) + 1
        if topic not in triplet_sent_counts:
            triplet_sent_counts[topic] = {s: 0 for s in VALID_SENTIMENTS}

        res = parse_annotation(row["annotation"], row["comment_text"])
        if res.is_valid:
            for t in res.triplets:
                triplet_sent_counts[topic][t.sentiment] += 1

    # Order topics by descending comment count (deterministic tie-break by name)
    ordered_topics = sorted(
        comment_counts.keys(),
        key=lambda t: (-comment_counts[t], t),
    )

    comment_rows = []
    sentiment_rows = []
    for topic in ordered_topics:
        c_cnt = comment_counts[topic]
        comment_rows.append(
            {
                "topic": topic,
                "comment_count": c_cnt,
            }
        )
        s_map = triplet_sent_counts[topic]
        t_total = sum(s_map.values())
        sentiment_rows.append(
            {
                "topic": topic,
                "Pos": s_map["Pos"],
                "Neg": s_map["Neg"],
                "Neu": s_map["Neu"],
                "total_triplets": t_total,
            }
        )

    return {
        "topic_comments": pd.DataFrame(comment_rows),
        "topic_triplet_sentiments": pd.DataFrame(sentiment_rows),
    }


def export_topic_eda_csvs(
    csv_path: str | Path,
    out_dir: str | Path,
    missing_topic_label: str = "Missing topic",
) -> Dict[str, pd.DataFrame]:
    """Compute and export topic_comment_distribution.csv and topic_triplet_sentiment_distribution.csv."""
    tables = compute_topic_eda_tables(csv_path, missing_topic_label=missing_topic_label)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables["topic_comments"].to_csv(out / "topic_comment_distribution.csv", index=False, encoding="utf-8-sig")
    tables["topic_triplet_sentiments"].to_csv(
        out / "topic_triplet_sentiment_distribution.csv", index=False, encoding="utf-8-sig"
    )
    return tables


def counts_from_labels(labels_list: List[int], class_names: List[str]) -> Dict[str, int]:
    """Count occurrences per class name from integer label list."""
    counts = {c: 0 for c in class_names}
    for idx in labels_list:
        if 0 <= idx < len(class_names):
            counts[class_names[idx]] += 1
    return counts


def default_mention_distribution_meta(
    split: str,
    run_id: str,
    seed: int,
    max_span_width: int,
    pruning_ratio: float,
    epoch: int,
) -> Dict[str, Any]:
    return {
        "split": split,
        "run_id": run_id,
        "seed": seed,
        "W": max_span_width,
        "z": pruning_ratio,
        "epoch": epoch,
        "module": "mention",
        "injection_status": "not_applicable_all_enumerated_spans",
    }
