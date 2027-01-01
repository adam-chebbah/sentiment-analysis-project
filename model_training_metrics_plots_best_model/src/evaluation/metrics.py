"""Comprehensive evaluation metrics separated cleanly across all three levels.

Level 1: Mention-module classification (Target / Opinion / Invalid) + Span-pool pruning recall.
Level 2: Triplet-pair classification (Pos / Neg / Neu / Invalid) + optional conditional sentiment.
Level 3: End-to-end exact-triplet micro-P/R/F1 (primary project evaluation).

Also computes single-word vs multi-word breakdowns and confusion matrices (raw + row-normalized).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.load_annotations import Triplet
from src.utils import (
    MENTION_CLASSES,
    TRIPLET_CLASSES,
    TRIPLET_ID2LABEL,
    TRIPLET_LABEL2ID,
    VALID_SENTIMENTS,
)


def _safe_div(num: float, den: float) -> Optional[float]:
    if den == 0:
        return None
    return float(num / den)


def _fmt_na(val: Optional[float]) -> Any:
    return "NA" if val is None else round(float(val), 6)


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Return raw count confusion matrix of shape (num_classes, num_classes).

    Rows = actual/gold class; Columns = predicted class.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    if len(y_true) == 0:
        return cm
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def row_normalize_confusion_matrix(cm: np.ndarray) -> np.ndarray:
    """Row-normalize raw confusion matrix to percentages in [0, 100].

    Rows with zero support are left as np.nan (blank/NA rather than dividing by zero).
    """
    cm_float = cm.astype(np.float64)
    row_sums = cm_float.sum(axis=1, keepdims=True)
    norm = np.full_like(cm_float, np.nan, dtype=np.float64)
    valid = row_sums.squeeze(-1) > 0
    norm[valid] = (cm_float[valid] / row_sums[valid]) * 100.0
    return norm


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_names: Sequence[str],
    foreground_classes: Sequence[str],
    ap_metric_name: str = "AP",
) -> Dict[str, Any]:
    """Compute per-class Support, Pred Count, P, R, F1, TNR, AP, plus foreground & all-class macro-F1.

    Note: Recall and TPR are identical; only Recall is reported.
    Zero-support classes report NA for undefined metrics and are documented in included_classes.
    """
    num_classes = len(class_names)
    total = int(len(y_true))
    per_class: List[Dict[str, Any]] = []

    f1_by_class: Dict[str, Optional[float]] = {}
    support_by_class: Dict[str, int] = {}

    for c_idx, c_name in enumerate(class_names):
        if total == 0:
            tp = fp = fn = tn = support = pred_count = 0
        else:
            t_bin = (y_true == c_idx)
            p_bin = (y_pred == c_idx)
            tp = int(np.sum(t_bin & p_bin))
            fp = int(np.sum(~t_bin & p_bin))
            fn = int(np.sum(t_bin & ~p_bin))
            tn = int(np.sum(~t_bin & ~p_bin))
            support = int(np.sum(t_bin))
            pred_count = int(np.sum(p_bin))

        support_by_class[c_name] = support

        if support == 0:
            prec = _safe_div(tp, pred_count) if pred_count > 0 else None
            rec = None
            f1 = None
            tnr = _safe_div(tn, tn + fp)
            ap = None
        else:
            prec = _safe_div(tp, tp + fp) if (tp + fp) > 0 else 0.0
            rec = _safe_div(tp, tp + fn)
            f1 = (
                _safe_div(2.0 * prec * rec, prec + rec)
                if (prec is not None and rec is not None and (prec + rec) > 0)
                else 0.0
            )
            tnr = _safe_div(tn, tn + fp)
            # One-vs-rest AP using class probability scores (never hard predictions)
            if y_probs.size > 0 and 0 < support < total:
                ap = float(average_precision_score(t_bin.astype(np.int32), y_probs[:, c_idx]))
            else:
                ap = None

        f1_by_class[c_name] = f1
        per_class.append(
            {
                "class": c_name,
                "support": support,
                "predicted_count": pred_count,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": _fmt_na(prec),
                "recall": _fmt_na(rec),
                "f1": _fmt_na(f1),
                "tnr": _fmt_na(tnr),
                ap_metric_name: _fmt_na(ap),
            }
        )

    fg_included = [c for c in foreground_classes if support_by_class.get(c, 0) > 0 and f1_by_class.get(c) is not None]
    fg_macro_f1 = float(np.mean([f1_by_class[c] for c in fg_included])) if fg_included else None

    all_included = [c for c in class_names if support_by_class.get(c, 0) > 0 and f1_by_class.get(c) is not None]
    all_macro_f1 = float(np.mean([f1_by_class[c] for c in all_included])) if all_included else None

    cm_raw = compute_confusion_matrix(y_true, y_pred, num_classes)
    cm_norm = row_normalize_confusion_matrix(cm_raw)

    return {
        "total_candidates": total,
        "per_class": per_class,
        "foreground_macro_f1": fg_macro_f1,
        "foreground_included_classes": fg_included,
        "all_class_macro_f1": all_macro_f1,
        "all_included_classes": all_included,
        "confusion_raw": cm_raw,
        "confusion_row_normalized": cm_norm,
    }


def compute_span_pool_metrics(
    gold_target_sets: List[set],
    gold_opinion_sets: List[set],
    pred_target_pools: List[set],
    pred_opinion_pools: List[set],
    gold_triplets_list: List[List[Triplet]],
) -> Dict[str, Any]:
    """Compute exact-span Target/Opinion pool metrics and gold-pair survival rate."""

    def _pool_stats(gold_sets: List[set], pred_sets: List[set]) -> Dict[str, Any]:
        tp = pred_cnt = gold_cnt = 0
        for g, p in zip(gold_sets, pred_sets):
            tp += len(g.intersection(p))
            pred_cnt += len(p)
            gold_cnt += len(g)
        prec = _safe_div(tp, pred_cnt) if pred_cnt > 0 else (0.0 if gold_cnt > 0 else None)
        rec = _safe_div(tp, gold_cnt)
        f1 = (
            _safe_div(2.0 * prec * rec, prec + rec)
            if (prec is not None and rec is not None and (prec + rec) > 0)
            else (0.0 if gold_cnt > 0 else None)
        )
        return {
            "support": gold_cnt,
            "predicted_count": pred_cnt,
            "retained_gold_count": tp,
            "precision": _fmt_na(prec),
            "recall": _fmt_na(rec),
            "f1": _fmt_na(f1),
        }

    target_pool = _pool_stats(gold_target_sets, pred_target_pools)
    opinion_pool = _pool_stats(gold_opinion_sets, pred_opinion_pools)

    total_gold_triplets = 0
    survived_gold_triplets = 0
    target_only_survived = 0
    opinion_only_survived = 0

    for trips, tp_pool, op_pool in zip(gold_triplets_list, pred_target_pools, pred_opinion_pools):
        for t in trips:
            total_gold_triplets += 1
            t_ok = t.target_span in tp_pool
            o_ok = t.opinion_span in op_pool
            if t_ok and o_ok:
                survived_gold_triplets += 1
            elif t_ok:
                target_only_survived += 1
            elif o_ok:
                opinion_only_survived += 1

    survival_rate = _safe_div(survived_gold_triplets, total_gold_triplets)

    return {
        "target_pool": target_pool,
        "opinion_pool": opinion_pool,
        "gold_triplets_denominator": total_gold_triplets,
        "survived_gold_triplets": survived_gold_triplets,
        "target_only_survived": target_only_survived,
        "opinion_only_survived": opinion_only_survived,
        "gold_pair_survival_rate": survival_rate,
    }


def compute_conditional_sentiment_metrics(
    pair_gold_labels: np.ndarray,
    pair_probs: np.ndarray,
) -> Dict[str, Any]:
    """Conditional sentiment metrics on candidate pairs matching a gold (target, opinion) pair.

    Clearly labeled as conditional; NOT end-to-end ASTE performance.
    """
    invalid_id = TRIPLET_LABEL2ID["Invalid"]
    if len(pair_gold_labels) == 0:
        return {"support": 0, "accuracy": None, "macro_f1": None, "included_classes": []}

    valid_mask = pair_gold_labels != invalid_id
    if not np.any(valid_mask):
        return {"support": 0, "accuracy": None, "macro_f1": None, "included_classes": []}

    y_true = pair_gold_labels[valid_mask]
    # Predict argmax among the 3 sentiment classes only (Pos, Neg, Neu)
    sent_probs = pair_probs[valid_mask, :3]
    y_pred = np.argmax(sent_probs, axis=1)

    acc = float(np.mean(y_true == y_pred))
    f1s = []
    included = []
    for c_idx, c_name in enumerate(VALID_SENTIMENTS):
        t_bin = (y_true == c_idx)
        p_bin = (y_pred == c_idx)
        sup = int(np.sum(t_bin))
        if sup == 0:
            continue
        tp = int(np.sum(t_bin & p_bin))
        fp = int(np.sum(~t_bin & p_bin))
        fn = int(np.sum(t_bin & ~p_bin))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        included.append(c_name)

    macro_f1 = float(np.mean(f1s)) if f1s else None
    return {
        "support": int(np.sum(valid_mask)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "included_classes": included,
    }


def _triplet_to_key(t: Triplet) -> Tuple[Tuple[int, int], Tuple[int, int], str]:
    return (t.target_span, t.opinion_span, t.sentiment)


def compute_end_to_end_metrics(
    gold_triplets_list: List[List[Triplet]],
    pred_triplets_list: List[List[Triplet]],
) -> Dict[str, Any]:
    """Primary project evaluation: corpus-level exact-triplet micro-P/R/F1 + per-sentiment."""
    tp_total = 0
    pred_total = 0
    gold_total = 0

    sent_stats = {s: {"tp": 0, "pred": 0, "gold": 0} for s in VALID_SENTIMENTS}

    for g_list, p_list in zip(gold_triplets_list, pred_triplets_list):
        g_set = {_triplet_to_key(t) for t in g_list}
        p_set = {_triplet_to_key(t) for t in p_list}

        tp_set = g_set.intersection(p_set)
        tp_total += len(tp_set)
        pred_total += len(p_set)
        gold_total += len(g_set)

        for key in g_set:
            sent_stats[key[2]]["gold"] += 1
        for key in p_set:
            sent_stats[key[2]]["pred"] += 1
        for key in tp_set:
            sent_stats[key[2]]["tp"] += 1

    micro_p = tp_total / pred_total if pred_total > 0 else 0.0
    micro_r = tp_total / gold_total if gold_total > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    per_sentiment: List[Dict[str, Any]] = []
    macro_f1_vals = []
    included_sentiments = []
    for s in VALID_SENTIMENTS:
        st = sent_stats[s]
        g_cnt = st["gold"]
        p_cnt = st["pred"]
        tp = st["tp"]
        if g_cnt == 0:
            prec = _safe_div(tp, p_cnt) if p_cnt > 0 else None
            rec = None
            f1 = None
        else:
            prec = tp / p_cnt if p_cnt > 0 else 0.0
            rec = tp / g_cnt
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            macro_f1_vals.append(f1)
            included_sentiments.append(s)
        per_sentiment.append(
            {
                "sentiment": s,
                "tp": tp,
                "predicted_count": p_cnt,
                "gold_count": g_cnt,
                "precision": _fmt_na(prec),
                "recall": _fmt_na(rec),
                "f1": _fmt_na(f1),
            }
        )

    return {
        "micro_tp": tp_total,
        "micro_predicted_count": pred_total,
        "micro_gold_count": gold_total,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "per_sentiment": per_sentiment,
        "sentiment_macro_f1": float(np.mean(macro_f1_vals)) if macro_f1_vals else None,
        "sentiment_macro_included_classes": included_sentiments,
    }


def compute_length_breakdowns(
    mention_spans: List[Tuple[int, int]],
    mention_y_true: np.ndarray,
    mention_y_pred: np.ndarray,
    mention_y_probs: np.ndarray,
    pair_spans_all: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    pair_y_true: np.ndarray,
    pair_y_pred: np.ndarray,
    pair_y_probs: np.ndarray,
    gold_triplets_list: List[List[Triplet]],
    pred_triplets_list: List[List[Triplet]],
    ap_metric_name: str = "AP",
) -> List[Dict[str, Any]]:
    """Break down mention, triplet-pair, and end-to-end metrics by single- vs multi-word spans."""
    rows: List[Dict[str, Any]] = []

    # 1. Mention breakdown: single_word vs multi_word
    m_lengths = np.array([sp[1] - sp[0] + 1 for sp in mention_spans], dtype=np.int64)
    for grp_name, mask in (
        ("single_word", m_lengths == 1),
        ("multi_word", m_lengths >= 2),
    ):
        res = compute_multiclass_metrics(
            mention_y_true[mask] if len(m_lengths) else mention_y_true,
            mention_y_pred[mask] if len(m_lengths) else mention_y_pred,
            mention_y_probs[mask] if len(m_lengths) else mention_y_probs,
            class_names=MENTION_CLASSES,
            foreground_classes=("Target", "Opinion"),
            ap_metric_name=ap_metric_name,
        )
        for pc in res["per_class"]:
            rows.append(
                {
                    "module": "mention",
                    "length_group": grp_name,
                    "class": pc["class"],
                    "support": pc["support"],
                    "predicted_count": pc["predicted_count"],
                    "precision": pc["precision"],
                    "recall": pc["recall"],
                    "f1": pc["f1"],
                    "macro_f1_summary": _fmt_na(res["foreground_macro_f1"]),
                    "macro_f1_type": "foreground_macro_f1",
                    "included_classes": ",".join(res["foreground_included_classes"]),
                }
            )

    # 2. Triplet pair breakdown: both_single_word vs at_least_one_multi_word
    p_is_single_both = np.array(
        [
            (ps[0][1] - ps[0][0] + 1 == 1) and (ps[1][1] - ps[1][0] + 1 == 1)
            for ps in pair_spans_all
        ],
        dtype=bool,
    )
    for grp_name, mask in (
        ("both_single_word", p_is_single_both),
        ("at_least_one_multi_word", ~p_is_single_both),
    ):
        res = compute_multiclass_metrics(
            pair_y_true[mask] if len(p_is_single_both) else pair_y_true,
            pair_y_pred[mask] if len(p_is_single_both) else pair_y_pred,
            pair_y_probs[mask] if len(p_is_single_both) else pair_y_probs,
            class_names=TRIPLET_CLASSES,
            foreground_classes=VALID_SENTIMENTS,
            ap_metric_name=ap_metric_name,
        )
        for pc in res["per_class"]:
            rows.append(
                {
                    "module": "triplet_pair",
                    "length_group": grp_name,
                    "class": pc["class"],
                    "support": pc["support"],
                    "predicted_count": pc["predicted_count"],
                    "precision": pc["precision"],
                    "recall": pc["recall"],
                    "f1": pc["f1"],
                    "macro_f1_summary": _fmt_na(res["valid_macro_f1"] if "valid_macro_f1" in res else res["foreground_macro_f1"]),
                    "macro_f1_type": "valid_class_macro_f1",
                    "included_classes": ",".join(res["foreground_included_classes"]),
                }
            )

    # 3. End-to-end exact-triplet breakdown
    def _is_both_single(t: Triplet) -> bool:
        t_s, t_e = t.target_span
        o_s, o_e = t.opinion_span
        return (t_e - t_s + 1 == 1) and (o_e - o_s + 1 == 1)

    for grp_name, want_single in (
        ("both_single_word", True),
        ("at_least_one_multi_word", False),
    ):
        g_filt = [[t for t in gl if _is_both_single(t) == want_single] for gl in gold_triplets_list]
        p_filt = [[t for t in pl if _is_both_single(t) == want_single] for pl in pred_triplets_list]
        e2e = compute_end_to_end_metrics(g_filt, p_filt)
        rows.append(
            {
                "module": "end_to_end_triplet",
                "length_group": grp_name,
                "class": "ALL_EXACT",
                "support": e2e["micro_gold_count"],
                "predicted_count": e2e["micro_predicted_count"],
                "precision": _fmt_na(e2e["micro_precision"]) if e2e["micro_gold_count"] > 0 else "NA",
                "recall": _fmt_na(e2e["micro_recall"]) if e2e["micro_gold_count"] > 0 else "NA",
                "f1": _fmt_na(e2e["micro_f1"]) if e2e["micro_gold_count"] > 0 else "NA",
                "macro_f1_summary": _fmt_na(e2e["sentiment_macro_f1"]),
                "macro_f1_type": "sentiment_macro_f1",
                "included_classes": ",".join(e2e["sentiment_macro_included_classes"]),
            }
        )

    return rows


def decode_triplets_from_output(
    pair_spans: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    triplet_probs: np.ndarray,
) -> List[Triplet]:
    """Convert non-Invalid triplet predictions to Triplet objects using word indices."""
    invalid_id = TRIPLET_LABEL2ID["Invalid"]
    triplets: List[Triplet] = []
    if len(pair_spans) == 0 or triplet_probs.size == 0:
        return triplets

    preds = np.argmax(triplet_probs, axis=1)
    for (t_sp, o_sp), pred_id in zip(pair_spans, preds.tolist()):
        if pred_id == invalid_id:
            continue
        t_pos = tuple(range(t_sp[0], t_sp[1] + 1))
        o_pos = tuple(range(o_sp[0], o_sp[1] + 1))
        triplets.append(
            Triplet(
                target_positions=t_pos,
                opinion_positions=o_pos,
                sentiment=TRIPLET_ID2LABEL[pred_id],
            )
        )
    return triplets


def confusion_matrix_to_dataframe(
    cm: np.ndarray,
    class_names: Sequence[str],
    meta: Dict[str, Any],
) -> pd.DataFrame:
    """Convert raw or row-normalized confusion matrix to a labeled DataFrame with metadata."""
    rows: List[Dict[str, Any]] = []
    for r_idx, actual_name in enumerate(class_names):
        row = dict(meta)
        row["actual_class"] = actual_name
        for c_idx, pred_name in enumerate(class_names):
            val = cm[r_idx, c_idx]
            if isinstance(val, (float, np.floating)):
                row[pred_name] = "NA" if np.isnan(val) else round(float(val), 4)
            else:
                row[pred_name] = int(val)
        rows.append(row)
    return pd.DataFrame(rows)
