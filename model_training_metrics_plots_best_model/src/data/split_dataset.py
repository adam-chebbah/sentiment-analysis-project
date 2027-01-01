"""Topic-stratified train/validation/test splitter (70% / 15% / 15%).

Key design points:
- Stratifies by topic (all missing/null/NaN/empty topic values merged into 'Missing topic').
- Within each topic stratum, preserves has_triplet (1 if >=1 triplet, else 0) wherever counts permit.
- Documented fallback for very small strata (n < 3 or single-class tiny counts) so every row
  is deterministically assigned without failing or grouping by post_id.
- Saves readable CSVs (train.csv, validation.csv, test.csv) preserving original 6 columns,
  plus split_manifest.csv, split_report.csv, and split_metadata.json.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.load_annotations import load_raw_csv, normalize_topic, parse_annotation
from src.utils import REQUIRED_CSV_COLUMNS, is_missing_value, load_config, save_json, setup_logging


def _stable_row_id(row_index: int, comment_id: Any) -> str:
    if not is_missing_value(comment_id):
        return f"cid_{str(comment_id).strip()}"
    return f"row_{row_index:04d}"


def _allocate_counts(n: int, ratios: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Allocate n items into (train, val, test) using largest-remainder rounding.

    Guarantees sum == n and preserves representation across splits for n >= 3.
    """
    r_train, r_val, r_test = ratios
    if n <= 0:
        return (0, 0, 0)
    if n == 1:
        return (1, 0, 0)
    if n == 2:
        return (1, 1, 0)

    exact = [n * r_train, n * r_val, n * r_test]
    floors = [int(math.floor(x)) for x in exact]
    remainders = [x - f for x, f in zip(exact, floors)]
    leftover = n - sum(floors)

    order = sorted(range(3), key=lambda i: remainders[i], reverse=True)
    for k in range(leftover):
        floors[order[k]] += 1

    # When n >= 3, guarantee at least 1 sample in every split if ratios are all > 0
    if all(r > 0 for r in ratios):
        for i in range(3):
            if floors[i] == 0:
                donor = max(range(3), key=lambda j: floors[j])
                if floors[donor] > 1:
                    floors[donor] -= 1
                    floors[i] += 1

    return (floors[0], floors[1], floors[2])


def _assign_indices_with_exact_counts(
    indices: np.ndarray,
    counts: Tuple[int, int, int],
    rng: np.random.Generator,
) -> Dict[str, List[int]]:
    perm = rng.permutation(indices)
    n_tr, n_va, n_te = counts
    return {
        "train": perm[:n_tr].tolist(),
        "validation": perm[n_tr : n_tr + n_va].tolist(),
        "test": perm[n_tr + n_va : n_tr + n_va + n_te].tolist(),
    }


def _assign_topic_with_has_triplet(
    idx_pos: np.ndarray,
    idx_neg: np.ndarray,
    ratios: Tuple[float, float, float],
    rng: np.random.Generator,
    min_three_way: int,
) -> Tuple[Dict[str, List[int]], str]:
    """Split a single topic while preserving has_triplet proportion where counts permit."""
    all_idx = np.concatenate([idx_pos, idx_neg])
    n_total = len(all_idx)
    n_pos = len(idx_pos)
    n_neg = len(idx_neg)

    # Fallback 1: very small topic overall
    if n_total < min_three_way:
        counts = _allocate_counts(n_total, ratios)
        return _assign_indices_with_exact_counts(all_idx, counts, rng), (
            f"fallback_small_topic(n={n_total}<{min_three_way})"
        )

    # If only one has_triplet label is present, stratify at topic level only
    if n_pos == 0 or n_neg == 0:
        counts = _allocate_counts(n_total, ratios)
        present = "has_triplet=1_only" if n_neg == 0 else "has_triplet=0_only"
        return _assign_indices_with_exact_counts(all_idx, counts, rng), f"topic_only({present})"

    # If both labels have >= min_three_way examples, split each sub-stratum independently
    if n_pos >= min_three_way and n_neg >= min_three_way:
        c_pos = _allocate_counts(n_pos, ratios)
        c_neg = _allocate_counts(n_neg, ratios)
        a_pos = _assign_indices_with_exact_counts(idx_pos, c_pos, rng)
        a_neg = _assign_indices_with_exact_counts(idx_neg, c_neg, rng)
        merged = {s: a_pos[s] + a_neg[s] for s in ("train", "validation", "test")}
        return merged, "topic_and_has_triplet"

    # Fallback 2: topic has >=3 overall and both labels, but one sub-stratum is tiny (<3).
    # Allocate topic totals first to preserve all 3 splits for the topic, then distribute
    # the minority sub-stratum across train -> val -> test without overloading one split.
    target_counts = list(_allocate_counts(n_total, ratios))
    pos_perm = rng.permutation(idx_pos).tolist()
    neg_perm = rng.permutation(idx_neg).tolist()
    split_names = ["train", "validation", "test"]
    out: Dict[str, List[int]] = {"train": [], "validation": [], "test": []}

    # Place minority label items round-robin starting with train, respecting target capacities
    if len(pos_perm) <= len(neg_perm):
        minority, majority = pos_perm, neg_perm
    else:
        minority, majority = neg_perm, pos_perm

    caps = target_counts[:]
    # Distribute minority proportionally where capacity exists (train, val, test order)
    order_pref = [0, 1, 2]
    ptr = 0
    for item in minority:
        for _ in range(3):
            s_idx = order_pref[ptr % 3]
            ptr += 1
            if caps[s_idx] > 0:
                out[split_names[s_idx]].append(item)
                caps[s_idx] -= 1
                break

    # Fill remaining capacity with majority
    m_ptr = 0
    for s_idx, s_name in enumerate(split_names):
        need = caps[s_idx]
        out[s_name].extend(majority[m_ptr : m_ptr + need])
        m_ptr += need

    return out, f"fallback_tiny_substratum(pos={n_pos},neg={n_neg})"


def build_split_report(
    meta_df: pd.DataFrame,
    missing_label: str,
) -> pd.DataFrame:
    """Create a tidy split_report.csv with overall, sentiment, and topic counts."""
    rows: List[Dict[str, Any]] = []
    splits = ["train", "validation", "test", "total"]

    for split_name in splits:
        sub = meta_df if split_name == "total" else meta_df[meta_df["split"] == split_name]
        n_comments = len(sub)
        n_with = int((sub["has_triplet"] == 1).sum())
        n_without = int((sub["has_triplet"] == 0).sum())
        n_trips = int(sub["n_triplets"].sum())
        n_pos = int(sub["n_pos"].sum())
        n_neg = int(sub["n_neg"].sum())
        n_neu = int(sub["n_neu"].sum())

        rows.append(
            {
                "split": split_name,
                "section": "overall",
                "category": "comments_total",
                "count": n_comments,
                "percentage": 100.0 if split_name == "total" else round(100.0 * n_comments / max(1, len(meta_df)), 2),
            }
        )
        rows.append(
            {
                "split": split_name,
                "section": "overall",
                "category": "comments_with_triplet",
                "count": n_with,
                "percentage": round(100.0 * n_with / max(1, n_comments), 2),
            }
        )
        rows.append(
            {
                "split": split_name,
                "section": "overall",
                "category": "comments_without_triplet",
                "count": n_without,
                "percentage": round(100.0 * n_without / max(1, n_comments), 2),
            }
        )
        rows.append(
            {
                "split": split_name,
                "section": "overall",
                "category": "triplets_total",
                "count": n_trips,
                "percentage": 100.0 if split_name == "total" else round(100.0 * n_trips / max(1, int(meta_df["n_triplets"].sum())), 2),
            }
        )
        for sent_name, sent_cnt in (("Pos", n_pos), ("Neg", n_neg), ("Neu", n_neu)):
            rows.append(
                {
                    "split": split_name,
                    "section": "triplet_sentiment",
                    "category": sent_name,
                    "count": sent_cnt,
                    "percentage": round(100.0 * sent_cnt / max(1, n_trips), 2),
                }
            )

    # Topic distribution (including Missing topic)
    all_topics = (
        meta_df["topic_stratum"].value_counts().index.tolist()
    )
    if missing_label in all_topics:
        all_topics = [t for t in all_topics if t != missing_label] + [missing_label]

    for topic in all_topics:
        for split_name in splits:
            sub = meta_df if split_name == "total" else meta_df[meta_df["split"] == split_name]
            t_sub = sub[sub["topic_stratum"] == topic]
            cnt = len(t_sub)
            denom = max(1, len(meta_df[meta_df["topic_stratum"] == topic]))
            rows.append(
                {
                    "split": split_name,
                    "section": "topic_comments",
                    "category": topic,
                    "count": cnt,
                    "percentage": round(100.0 * cnt / denom, 2),
                }
            )

    return pd.DataFrame(rows)


def split_dataset(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform topic-stratified train/validation/test split and save readable CSVs."""
    logger = setup_logging("aste.split", level=cfg.get("logging", {}).get("level", "INFO"))
    paths = cfg["paths"]
    split_cfg = cfg["split"]

    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["val_ratio"])
    test_ratio = float(split_cfg["test_ratio"])
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio} + {val_ratio} + {test_ratio}"
        )

    seed = int(split_cfg["seed"])
    missing_label = str(split_cfg.get("missing_topic_label", "Missing topic"))
    stratify_by_has_triplet = bool(split_cfg.get("stratify_by_has_triplet", True))
    min_three_way = int(split_cfg.get("min_stratum_for_three_way", 3))
    ratios = (train_ratio, val_ratio, test_ratio)

    # Read from raw CSV directly to preserve exact original formatting of the 6 columns
    raw_csv = Path(paths["raw_csv"])
    logger.info("Reading raw CSV from %s for topic-stratified split (seed=%d)", raw_csv, seed)
    df = load_raw_csv(raw_csv)

    # Compute stratification metadata strictly from existing annotations (no re-annotation)
    row_ids: List[str] = []
    topics: List[str] = []
    has_triplet: List[int] = []
    n_triplets: List[int] = []
    n_pos: List[int] = []
    n_neg: List[int] = []
    n_neu: List[int] = []
    ann_valid: List[bool] = []

    for idx, (_, row) in enumerate(df.iterrows()):
        row_ids.append(_stable_row_id(idx, row["comment_id"]))
        topics.append(normalize_topic(row["topic"], missing_label=missing_label))
        res = parse_annotation(row["annotation"], row["comment_text"])
        ann_valid.append(res.is_valid)
        trips = res.triplets if res.is_valid else []
        n_triplets.append(len(trips))
        has_triplet.append(1 if len(trips) > 0 else 0)
        n_pos.append(sum(1 for t in trips if t.sentiment == "Pos"))
        n_neg.append(sum(1 for t in trips if t.sentiment == "Neg"))
        n_neu.append(sum(1 for t in trips if t.sentiment == "Neu"))

    invalid_count = sum(1 for v in ann_valid if not v)
    if invalid_count > 0:
        logger.warning(
            "Found %d rows with invalid annotations. They are NOT silently dropped; "
            "assigned has_triplet=0 for stratification. Inspect data_quality_issues.csv.",
            invalid_count,
        )

    meta_df = pd.DataFrame(
        {
            "row_index": list(range(len(df))),
            "row_id": row_ids,
            "comment_id": df["comment_id"],
            "topic_raw": df["topic"],
            "topic_stratum": topics,
            "has_triplet": has_triplet,
            "n_triplets": n_triplets,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_neu": n_neu,
            "annotation_valid": ann_valid,
        }
    )

    rng = np.random.default_rng(seed)
    assigned_split: List[str] = [""] * len(df)
    stratum_strategy: Dict[str, str] = {}

    for topic in sorted(meta_df["topic_stratum"].unique().tolist()):
        t_mask = meta_df["topic_stratum"] == topic
        t_indices = meta_df.loc[t_mask, "row_index"].to_numpy()
        if stratify_by_has_triplet:
            pos_idx = meta_df.loc[t_mask & (meta_df["has_triplet"] == 1), "row_index"].to_numpy()
            neg_idx = meta_df.loc[t_mask & (meta_df["has_triplet"] == 0), "row_index"].to_numpy()
            assign, strategy = _assign_topic_with_has_triplet(
                pos_idx, neg_idx, ratios, rng, min_three_way
            )
        else:
            counts = _allocate_counts(len(t_indices), ratios)
            assign = _assign_indices_with_exact_counts(t_indices, counts, rng)
            strategy = "topic_only"

        stratum_strategy[topic] = strategy
        for split_name, idx_list in assign.items():
            for i in idx_list:
                assigned_split[i] = split_name

    assert all(s in ("train", "validation", "test") for s in assigned_split), "Unassigned rows remain!"
    meta_df["split"] = assigned_split
    meta_df["stratum_strategy"] = [stratum_strategy[t] for t in meta_df["topic_stratum"]]

    # Save exact original columns in each split CSV
    orig_cols = list(REQUIRED_CSV_COLUMNS)
    train_df = df.loc[meta_df["split"] == "train", orig_cols].copy()
    val_df = df.loc[meta_df["split"] == "validation", orig_cols].copy()
    test_df = df.loc[meta_df["split"] == "test", orig_cols].copy()

    splits_dir = Path(paths["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(paths["train_csv"], index=False, encoding="utf-8-sig")
    val_df.to_csv(paths["validation_csv"], index=False, encoding="utf-8-sig")
    test_df.to_csv(paths["test_csv"], index=False, encoding="utf-8-sig")

    # Manifest and report
    manifest_df = meta_df[
        [
            "row_index",
            "row_id",
            "comment_id",
            "topic_stratum",
            "has_triplet",
            "n_triplets",
            "n_pos",
            "n_neg",
            "n_neu",
            "split",
            "stratum_strategy",
        ]
    ].copy()
    manifest_df.to_csv(paths["split_manifest_csv"], index=False, encoding="utf-8-sig")

    report_df = build_split_report(meta_df, missing_label=missing_label)
    report_df.to_csv(paths["split_report_csv"], index=False, encoding="utf-8-sig")

    metadata = {
        "raw_csv": str(raw_csv),
        "seed": seed,
        "ratios": {"train": train_ratio, "validation": val_ratio, "test": test_ratio},
        "missing_topic_label": missing_label,
        "stratify_by_topic": True,
        "stratify_by_has_triplet": stratify_by_has_triplet,
        "grouped_by_post_id": False,
        "min_stratum_for_three_way": min_three_way,
        "counts": {
            "total": len(df),
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "per_topic_strategy": stratum_strategy,
    }
    save_json(metadata, paths["split_metadata_json"])

    logger.info(
        "Split complete | train=%d (%.1f%%) | validation=%d (%.1f%%) | test=%d (%.1f%%)",
        len(train_df),
        100.0 * len(train_df) / len(df),
        len(val_df),
        100.0 * len(val_df) / len(df),
        len(test_df),
        100.0 * len(test_df) / len(df),
    )
    fallback_topics = {t: s for t, s in stratum_strategy.items() if "fallback" in s}
    if fallback_topics:
        logger.info("Documented fallbacks used for %d topic strata: %s", len(fallback_topics), fallback_topics)

    return train_df, val_df, test_df, report_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Create topic-stratified train/val/test CSV splits.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Override split random seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["split"]["seed"] = args.seed
    split_dataset(cfg)


if __name__ == "__main__":
    main()
