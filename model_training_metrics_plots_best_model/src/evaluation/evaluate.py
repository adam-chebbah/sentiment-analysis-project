"""Evaluation runner (strictly NO gold injection) and CSV/plot artifact exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import ASTESample
from src.data.load_annotations import Triplet
from src.evaluation.distributions import build_distribution_rows, counts_from_labels
from src.evaluation.metrics import (
    compute_conditional_sentiment_metrics,
    compute_end_to_end_metrics,
    compute_length_breakdowns,
    compute_multiclass_metrics,
    compute_span_pool_metrics,
    confusion_matrix_to_dataframe,
    decode_triplets_from_output,
)
from src.evaluation.plots import plot_paired_confusion_matrix
from src.models.aste_model import DziriBERTASTEModel
from src.training.losses import compute_batch_loss
from src.utils import MENTION_CLASSES, TRIPLET_CLASSES, VALID_SENTIMENTS


def _append_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, df], ignore_index=True)
        combined.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig")


@torch.no_grad()
def evaluate_split(
    model: DziriBERTASTEModel,
    dataloader: DataLoader,
    device: torch.device,
    use_fp16: bool,
    split_name: str,
    run_id: str,
    seed: int,
    epoch: int,
    lambda_mention: float = 1.0,
    lambda_triplet: float = 1.0,
    mention_class_weights: Optional[torch.Tensor] = None,
    triplet_class_weights: Optional[torch.Tensor] = None,
    ap_metric_name: str = "AP",
    collect_predictions: bool = False,
) -> Dict[str, Any]:
    """Run full injection-free evaluation on a DataLoader and return all structured metrics."""
    model.eval()

    total_loss_sum = 0.0
    mention_loss_sum = 0.0
    triplet_loss_sum = 0.0
    n_samples_total = 0

    mention_spans_all: List[Tuple[int, int]] = []
    mention_y_true_list: List[int] = []
    mention_y_pred_list: List[int] = []
    mention_y_probs_list: List[np.ndarray] = []

    pair_spans_all: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    pair_y_true_list: List[int] = []
    pair_y_pred_list: List[int] = []
    pair_y_probs_list: List[np.ndarray] = []

    gold_target_sets: List[set] = []
    gold_opinion_sets: List[set] = []
    pred_target_pools: List[set] = []
    pred_opinion_pools: List[set] = []

    gold_triplets_list: List[List[Triplet]] = []
    pred_triplets_list: List[List[Triplet]] = []
    prediction_rows: List[Dict[str, Any]] = []

    n_gold_targets_total = 0
    n_gold_targets_retained = 0
    n_gold_opinions_total = 0
    n_gold_opinions_retained = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        word_ids = batch["word_ids"].to(device)
        word_counts = batch["word_counts"]
        samples: List[ASTESample] = batch["samples"]
        batch_size = len(samples)

        with torch.amp.autocast("cuda", enabled=use_fp16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                word_ids=word_ids,
                word_counts=word_counts,
                gold_target_spans_batch=[s.gold_target_spans for s in samples],
                gold_opinion_spans_batch=[s.gold_opinion_spans for s in samples],
                gold_triplets_batch=[s.triplets for s in samples],
                row_ids=[s.row_id for s in samples],
                inject_gold=False,  # STRICTLY disabled during evaluation
            )
            losses = compute_batch_loss(
                outputs=outputs,
                lambda_mention=lambda_mention,
                lambda_triplet=lambda_triplet,
                mention_class_weights=mention_class_weights,
                triplet_class_weights=triplet_class_weights,
                is_training=False,
            )

        total_loss_sum += float(losses.total_loss.item()) * batch_size
        mention_loss_sum += float(losses.mention_loss.item()) * batch_size
        triplet_loss_sum += float(losses.triplet_loss.item()) * batch_size
        n_samples_total += batch_size

        for sample, out in zip(samples, outputs):
            # Mention candidates
            mention_spans_all.extend(out.spans)
            if out.mention_labels is not None and out.mention_logits.size(0) > 0:
                m_probs = out.mention_probs.float().cpu().numpy()
                m_true = out.mention_labels.cpu().numpy()
                m_pred = np.argmax(m_probs, axis=1)
                mention_y_true_list.extend(m_true.tolist())
                mention_y_pred_list.extend(m_pred.tolist())
                mention_y_probs_list.append(m_probs)

            # Pruning & pool diagnostics
            gold_target_sets.append(set(sample.gold_target_spans))
            gold_opinion_sets.append(set(sample.gold_opinion_spans))
            pred_target_pools.append(set(out.pruning.target_pool_spans))
            pred_opinion_pools.append(set(out.pruning.opinion_pool_spans))

            n_gold_targets_total += out.pruning.n_gold_targets_in_candidates
            n_gold_targets_retained += out.pruning.n_gold_targets_retained_before_injection
            n_gold_opinions_total += out.pruning.n_gold_opinions_in_candidates
            n_gold_opinions_retained += out.pruning.n_gold_opinions_retained_before_injection

            # Triplet candidate pairs
            pair_spans_all.extend(out.pair_spans)
            if out.triplet_labels is not None and out.triplet_logits.size(0) > 0:
                p_probs = out.triplet_probs.float().cpu().numpy()
                p_true = out.triplet_labels.cpu().numpy()
                p_pred = np.argmax(p_probs, axis=1)
                pair_y_true_list.extend(p_true.tolist())
                pair_y_pred_list.extend(p_pred.tolist())
                pair_y_probs_list.append(p_probs)
            else:
                p_probs = np.zeros((0, len(TRIPLET_CLASSES)), dtype=np.float32)

            pred_trips = decode_triplets_from_output(out.pair_spans, p_probs)
            gold_triplets_list.append(sample.triplets)
            pred_triplets_list.append(pred_trips)

            if collect_predictions:
                gold_keys = {(t.target_span, t.opinion_span, t.sentiment) for t in sample.triplets}
                pred_keys = {(t.target_span, t.opinion_span, t.sentiment) for t in pred_trips}
                prediction_rows.append(
                    {
                        "comment_id": sample.comment_id if sample.comment_id is not None else "",
                        "row_id": sample.row_id,
                        "topic": sample.topic,
                        "comment_text": sample.comment_text,
                        "gold_triplets": json.dumps(
                            [t.to_text_dict(sample.words) for t in sample.triplets],
                            ensure_ascii=False,
                        ),
                        "predicted_triplets": json.dumps(
                            [t.to_text_dict(sample.words) for t in pred_trips],
                            ensure_ascii=False,
                        ),
                        "gold_annotation_raw": repr([t.to_raw_tuple() for t in sample.triplets]),
                        "pred_annotation_raw": repr([t.to_raw_tuple() for t in pred_trips]),
                        "exact_match": gold_keys == pred_keys,
                    }
                )

    denom = max(1, n_samples_total)
    mention_y_true = np.array(mention_y_true_list, dtype=np.int64)
    mention_y_pred = np.array(mention_y_pred_list, dtype=np.int64)
    mention_y_probs = (
        np.vstack(mention_y_probs_list)
        if mention_y_probs_list
        else np.zeros((0, len(MENTION_CLASSES)), dtype=np.float32)
    )

    pair_y_true = np.array(pair_y_true_list, dtype=np.int64)
    pair_y_pred = np.array(pair_y_pred_list, dtype=np.int64)
    pair_y_probs = (
        np.vstack(pair_y_probs_list)
        if pair_y_probs_list
        else np.zeros((0, len(TRIPLET_CLASSES)), dtype=np.float32)
    )

    mention_metrics = compute_multiclass_metrics(
        y_true=mention_y_true,
        y_pred=mention_y_pred,
        y_probs=mention_y_probs,
        class_names=MENTION_CLASSES,
        foreground_classes=("Target", "Opinion"),
        ap_metric_name=ap_metric_name,
    )
    triplet_pair_metrics = compute_multiclass_metrics(
        y_true=pair_y_true,
        y_pred=pair_y_pred,
        y_probs=pair_y_probs,
        class_names=TRIPLET_CLASSES,
        foreground_classes=VALID_SENTIMENTS,
        ap_metric_name=ap_metric_name,
    )
    span_pool_metrics = compute_span_pool_metrics(
        gold_target_sets=gold_target_sets,
        gold_opinion_sets=gold_opinion_sets,
        pred_target_pools=pred_target_pools,
        pred_opinion_pools=pred_opinion_pools,
        gold_triplets_list=gold_triplets_list,
    )
    cond_sentiment = compute_conditional_sentiment_metrics(pair_y_true, pair_y_probs)
    e2e_metrics = compute_end_to_end_metrics(gold_triplets_list, pred_triplets_list)
    length_rows = compute_length_breakdowns(
        mention_spans=mention_spans_all,
        mention_y_true=mention_y_true,
        mention_y_pred=mention_y_pred,
        mention_y_probs=mention_y_probs,
        pair_spans_all=pair_spans_all,
        pair_y_true=pair_y_true,
        pair_y_pred=pair_y_pred,
        pair_y_probs=pair_y_probs,
        gold_triplets_list=gold_triplets_list,
        pred_triplets_list=pred_triplets_list,
        ap_metric_name=ap_metric_name,
    )

    mention_gold_counts = counts_from_labels(mention_y_true_list, MENTION_CLASSES)
    mention_pred_counts = counts_from_labels(mention_y_pred_list, MENTION_CLASSES)
    pair_gold_counts = counts_from_labels(pair_y_true_list, TRIPLET_CLASSES)
    pair_pred_counts = counts_from_labels(pair_y_pred_list, TRIPLET_CLASSES)

    return {
        "meta": {
            "split": split_name,
            "run_id": run_id,
            "seed": seed,
            "W": model.max_span_width,
            "z": model.pruning_ratio,
            "epoch": epoch,
            "eval_mode": "evaluation_no_injection",
            "gold_injection_enabled": False,
        },
        "losses": {
            "total_loss": total_loss_sum / denom,
            "mention_loss": mention_loss_sum / denom,
            "triplet_loss": triplet_loss_sum / denom,
        },
        "mention_metrics": mention_metrics,
        "triplet_pair_metrics": triplet_pair_metrics,
        "span_pool_metrics": span_pool_metrics,
        "conditional_sentiment": cond_sentiment,
        "end_to_end_metrics": e2e_metrics,
        "length_breakdown_rows": length_rows,
        "distributions": {
            "mention_gold_counts": mention_gold_counts,
            "mention_pred_counts": mention_pred_counts,
            "pair_gold_counts": pair_gold_counts,
            "pair_pred_counts": pair_pred_counts,
        },
        "pruning_raw_counts": {
            "gold_targets_in_candidates": n_gold_targets_total,
            "gold_targets_retained": n_gold_targets_retained,
            "gold_opinions_in_candidates": n_gold_opinions_total,
            "gold_opinions_retained": n_gold_opinions_retained,
        },
        "predictions_df": pd.DataFrame(prediction_rows) if collect_predictions else None,
    }


def export_evaluation_artifacts(
    eval_results: List[Dict[str, Any]],
    metrics_dir: str | Path,
    plots_dir: str | Path,
    train_opt_pair_dist_rows: Optional[List[Dict[str, Any]]] = None,
    dpi: int = 150,
    generate_plots: bool = True,
) -> None:
    """Export all required machine-readable CSVs and paired confusion-matrix figures."""
    m_dir = Path(metrics_dir)
    p_dir = Path(plots_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    p_dir.mkdir(parents=True, exist_ok=True)

    mention_pc_rows: List[Dict[str, Any]] = []
    triplet_pc_rows: List[Dict[str, Any]] = []
    pool_rows: List[Dict[str, Any]] = []
    e2e_rows: List[Dict[str, Any]] = []
    pruning_rows: List[Dict[str, Any]] = []
    length_rows: List[Dict[str, Any]] = []
    mention_dist_rows: List[Dict[str, Any]] = []
    triplet_dist_rows: List[Dict[str, Any]] = []
    m_cm_raw_dfs: List[pd.DataFrame] = []
    m_cm_norm_dfs: List[pd.DataFrame] = []
    t_cm_raw_dfs: List[pd.DataFrame] = []
    t_cm_norm_dfs: List[pd.DataFrame] = []

    if train_opt_pair_dist_rows:
        triplet_dist_rows.extend(train_opt_pair_dist_rows)

    for res in eval_results:
        meta = res["meta"]
        split = meta["split"]

        # 1. Mention per-class
        mm = res["mention_metrics"]
        for pc in mm["per_class"]:
            row = dict(meta)
            row["module"] = "mention"
            row["total_candidates"] = mm["total_candidates"]
            row.update(pc)
            row["foreground_macro_f1"] = (
                "NA" if mm["foreground_macro_f1"] is None else round(mm["foreground_macro_f1"], 6)
            )
            row["foreground_included_classes"] = ",".join(mm["foreground_included_classes"])
            row["all_class_macro_f1"] = (
                "NA" if mm["all_class_macro_f1"] is None else round(mm["all_class_macro_f1"], 6)
            )
            row["all_included_classes"] = ",".join(mm["all_included_classes"])
            mention_pc_rows.append(row)

        # 2. Triplet-pair per-class
        tm = res["triplet_pair_metrics"]
        cond = res["conditional_sentiment"]
        for pc in tm["per_class"]:
            row = dict(meta)
            row["module"] = "triplet_pair"
            row["total_candidates"] = tm["total_candidates"]
            row.update(pc)
            row["valid_class_macro_f1"] = (
                "NA" if tm["foreground_macro_f1"] is None else round(tm["foreground_macro_f1"], 6)
            )
            row["valid_included_classes"] = ",".join(tm["foreground_included_classes"])
            row["all_class_macro_f1"] = (
                "NA" if tm["all_class_macro_f1"] is None else round(tm["all_class_macro_f1"], 6)
            )
            row["all_included_classes"] = ",".join(tm["all_included_classes"])
            row["conditional_sentiment_support"] = cond["support"]
            row["conditional_sentiment_accuracy"] = (
                "NA" if cond["accuracy"] is None else round(cond["accuracy"], 6)
            )
            row["conditional_sentiment_macro_f1"] = (
                "NA" if cond["macro_f1"] is None else round(cond["macro_f1"], 6)
            )
            triplet_pc_rows.append(row)

        # 3. Span-pool detection metrics
        spm = res["span_pool_metrics"]
        for pool_name in ("target_pool", "opinion_pool"):
            row = dict(meta)
            row["pool"] = pool_name
            row.update(spm[pool_name])
            pool_rows.append(row)

        # 4. Pruning metrics (includes gold-pair survival rate with explicit denominator)
        prow = dict(meta)
        prow["target_pool_recall"] = spm["target_pool"]["recall"]
        prow["opinion_pool_recall"] = spm["opinion_pool"]["recall"]
        prow["target_pool_precision"] = spm["target_pool"]["precision"]
        prow["opinion_pool_precision"] = spm["opinion_pool"]["precision"]
        prow["gold_triplets_denominator"] = spm["gold_triplets_denominator"]
        prow["survived_gold_triplets"] = spm["survived_gold_triplets"]
        prow["target_only_survived"] = spm["target_only_survived"]
        prow["opinion_only_survived"] = spm["opinion_only_survived"]
        prow["gold_pair_survival_rate"] = (
            "NA"
            if spm["gold_pair_survival_rate"] is None
            else round(spm["gold_pair_survival_rate"], 6)
        )
        prow.update(res["pruning_raw_counts"])
        pruning_rows.append(prow)

        # 5. End-to-end exact-triplet metrics
        e2e = res["end_to_end_metrics"]
        erow_all = dict(meta)
        erow_all.update(
            {
                "scope": "ALL_MICRO",
                "tp": e2e["micro_tp"],
                "predicted_count": e2e["micro_predicted_count"],
                "gold_count": e2e["micro_gold_count"],
                "precision": round(e2e["micro_precision"], 6),
                "recall": round(e2e["micro_recall"], 6),
                "f1": round(e2e["micro_f1"], 6),
                "sentiment_macro_f1": (
                    "NA"
                    if e2e["sentiment_macro_f1"] is None
                    else round(e2e["sentiment_macro_f1"], 6)
                ),
                "sentiment_macro_included_classes": ",".join(
                    e2e["sentiment_macro_included_classes"]
                ),
                "gold_pair_survival_rate": prow["gold_pair_survival_rate"],
                "target_pruning_recall": spm["target_pool"]["recall"],
                "opinion_pruning_recall": spm["opinion_pool"]["recall"],
            }
        )
        e2e_rows.append(erow_all)
        for s_item in e2e["per_sentiment"]:
            srow = dict(meta)
            srow.update(
                {
                    "scope": f"sentiment_{s_item['sentiment']}",
                    "tp": s_item["tp"],
                    "predicted_count": s_item["predicted_count"],
                    "gold_count": s_item["gold_count"],
                    "precision": s_item["precision"],
                    "recall": s_item["recall"],
                    "f1": s_item["f1"],
                    "sentiment_macro_f1": (
                        "NA"
                        if e2e["sentiment_macro_f1"] is None
                        else round(e2e["sentiment_macro_f1"], 6)
                    ),
                    "sentiment_macro_included_classes": ",".join(
                        e2e["sentiment_macro_included_classes"]
                    ),
                    "gold_pair_survival_rate": prow["gold_pair_survival_rate"],
                    "target_pruning_recall": spm["target_pool"]["recall"],
                    "opinion_pruning_recall": spm["opinion_pool"]["recall"],
                }
            )
            e2e_rows.append(srow)

        # 6. Length breakdown
        for lr in res["length_breakdown_rows"]:
            row = dict(meta)
            row.update(lr)
            length_rows.append(row)

        # 7. Distributions (gold candidates + predicted counts kept distinctly labeled)
        dist = res["distributions"]
        m_meta = dict(meta, module="mention", injection_status="all_enumerated_spans")
        mention_dist_rows.extend(
            build_distribution_rows(dist["mention_gold_counts"], MENTION_CLASSES, m_meta, "gold_candidates")
        )
        mention_dist_rows.extend(
            build_distribution_rows(dist["mention_pred_counts"], MENTION_CLASSES, m_meta, "model_predicted")
        )

        p_meta = dict(meta, module="triplet_pair", injection_status="before_injection_no_injection_eval")
        triplet_dist_rows.extend(
            build_distribution_rows(dist["pair_gold_counts"], TRIPLET_CLASSES, p_meta, "gold_candidates")
        )
        triplet_dist_rows.extend(
            build_distribution_rows(dist["pair_pred_counts"], TRIPLET_CLASSES, p_meta, "model_predicted")
        )

        # 8. Confusion matrices (CSVs + side-by-side plots)
        m_cm_raw_dfs.append(
            confusion_matrix_to_dataframe(mm["confusion_raw"], MENTION_CLASSES, dict(meta, module="mention"))
        )
        m_cm_norm_dfs.append(
            confusion_matrix_to_dataframe(
                mm["confusion_row_normalized"], MENTION_CLASSES, dict(meta, module="mention")
            )
        )
        t_cm_raw_dfs.append(
            confusion_matrix_to_dataframe(
                tm["confusion_raw"], TRIPLET_CLASSES, dict(meta, module="triplet_pair")
            )
        )
        t_cm_norm_dfs.append(
            confusion_matrix_to_dataframe(
                tm["confusion_row_normalized"], TRIPLET_CLASSES, dict(meta, module="triplet_pair")
            )
        )

        if generate_plots:
            plot_paired_confusion_matrix(
                mm["confusion_raw"],
                mm["confusion_row_normalized"],
                MENTION_CLASSES,
                title=f"Mention Module Confusion Matrix — {split} (no injection, W={meta['W']}, epoch={meta['epoch']})",
                save_path=p_dir / f"mention_confusion_matrix_{split}.png",
                dpi=dpi,
            )
            plot_paired_confusion_matrix(
                tm["confusion_raw"],
                tm["confusion_row_normalized"],
                TRIPLET_CLASSES,
                title=f"Triplet Pair Confusion Matrix — {split} (no injection, W={meta['W']}, z={meta['z']}, epoch={meta['epoch']})",
                save_path=p_dir / f"triplet_confusion_matrix_{split}.png",
                dpi=dpi,
            )

        # Save test predictions CSV when present
        if split == "test" and res.get("predictions_df") is not None:
            res["predictions_df"].to_csv(m_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(mention_pc_rows).to_csv(m_dir / "mention_per_class.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(triplet_pc_rows).to_csv(m_dir / "triplet_pair_per_class.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pool_rows).to_csv(m_dir / "mention_span_pool_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(e2e_rows).to_csv(m_dir / "end_to_end_triplet_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pruning_rows).to_csv(m_dir / "pruning_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(length_rows).to_csv(m_dir / "length_breakdown.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mention_dist_rows).to_csv(
        m_dir / "mention_class_distribution.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(triplet_dist_rows).to_csv(
        m_dir / "triplet_pair_class_distribution.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(m_cm_raw_dfs, ignore_index=True).to_csv(
        m_dir / "mention_confusion_raw.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(m_cm_norm_dfs, ignore_index=True).to_csv(
        m_dir / "mention_confusion_row_normalized.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(t_cm_raw_dfs, ignore_index=True).to_csv(
        m_dir / "triplet_confusion_raw.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(t_cm_norm_dfs, ignore_index=True).to_csv(
        m_dir / "triplet_confusion_row_normalized.csv", index=False, encoding="utf-8-sig"
    )
