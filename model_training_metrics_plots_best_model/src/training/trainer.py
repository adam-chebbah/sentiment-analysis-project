"""Joint ASTE Trainer with FP16 AMP, gradient accumulation, resumable checkpoints,
injection-free train evaluation, early stopping, and full metric/plot exports."""

from __future__ import annotations

import datetime as dt
import logging
import math
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from src.data.dataset import ASTESample
from src.evaluation.distributions import build_distribution_rows, export_topic_eda_csvs
from src.evaluation.evaluate import evaluate_split, export_evaluation_artifacts
from src.evaluation.plots import plot_learning_curves, plot_topic_eda
from src.models.aste_model import DziriBERTASTEModel
from src.models.pruning import dual_channel_prune
from src.models.triplet_module import build_candidate_pairs, build_pair_labels
from src.training.losses import compute_batch_loss, summarize_class_counts_for_weights
from src.utils import (
    MENTION_CLASSES,
    TRIPLET_CLASSES,
    get_rng_state,
    load_json,
    restore_rng_state,
    save_config,
    save_json,
)


def _compute_train_class_counts(
    dataset: Any,
    max_span_width: int,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Estimate mention and rough triplet class counts from training split ONLY for class weights."""
    from src.models.span_enumeration import enumerate_spans

    m_counts = {c: 0 for c in MENTION_CLASSES}
    t_counts = {c: 0 for c in TRIPLET_CLASSES}
    for s in dataset.samples:
        spans = enumerate_spans(len(s.words), max_span_width)
        t_set = set(s.gold_target_spans)
        o_set = set(s.gold_opinion_spans)
        for sp in spans:
            if sp in t_set:
                m_counts["Target"] += 1
            elif sp in o_set:
                m_counts["Opinion"] += 1
            else:
                m_counts["Invalid"] += 1

        # Approximate gold pair counts assuming gold spans survive pruning
        n_t = len(s.gold_target_spans)
        n_o = len(s.gold_opinion_spans)
        pos_map = {(t.target_span, t.opinion_span): t.sentiment for t in s.triplets}
        for ts in s.gold_target_spans:
            for os_ in s.gold_opinion_spans:
                if (ts, os_) in pos_map:
                    t_counts[pos_map[(ts, os_)]] += 1
                else:
                    t_counts["Invalid"] += 1
        # Add rough background invalid pairs expected under pooling
        k_est = max(1, int(math.ceil(0.5 * len(s.words)))) if len(s.words) > 0 else 0
        t_counts["Invalid"] += max(0, k_est * k_est - n_t * n_o)
    return m_counts, t_counts


def save_epoch_checkpoint(
    ckpt_dir: Path,
    epoch: int,
    global_step: int,
    model: DziriBERTASTEModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[torch.amp.GradScaler],
    best_val_f1: float,
    best_epoch: int,
    patience_counter: int,
    learning_history: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Path:
    """Save a fully resumable training checkpoint under checkpoints/<run_id>/epoch_XXXX/."""
    epoch_dir = ckpt_dir / f"epoch_{epoch:04d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
        "patience_counter": patience_counter,
        "learning_history": learning_history,
        "config": cfg,
        "rng_state": get_rng_state(),
    }
    torch.save(payload, epoch_dir / "checkpoint.pt")
    return epoch_dir


def load_epoch_checkpoint(
    ckpt_path: str | Path,
    model: DziriBERTASTEModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Load a resumable checkpoint directory (or .pt file) and restore states."""
    p = Path(ckpt_path)
    pt_file = p / "checkpoint.pt" if p.is_dir() else p
    if not pt_file.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {pt_file}")

    # weights_only=False required because checkpoint stores optimizer, RNG state, numpy state, config
    payload = torch.load(pt_file, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])
    if restore_rng:
        restore_rng_state(payload.get("rng_state"))
    return payload


def _copy_dir_contents(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in dst.iterdir():
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_file():
            shutil.copy2(item, target)
        elif item.is_dir():
            shutil.copytree(item, target)


def _should_promote_to_global_best(best_model_dir: Path, new_val_f1: float) -> bool:
    """Return True if this run should replace aste_outputs/best_model/ based on validation F1."""
    meta_file = best_model_dir / "model_config.json"
    if not meta_file.is_file():
        return True
    try:
        existing = load_json(meta_file)
        prev_f1 = existing.get("metadata", {}).get("best_val_exact_triplet_micro_f1", None)
        if prev_f1 is None:
            return True
        return new_val_f1 >= float(prev_f1)
    except Exception:
        return True


class ASTETrainer:
    """Manages end-to-end joint ASTE training, evaluation, checkpointing, and artifact export."""

    def __init__(
        self,
        model: DziriBERTASTEModel,
        tokenizer: Any,
        train_loader: DataLoader,
        train_eval_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader],
        cfg: Dict[str, Any],
        dirs: Dict[str, Path],
        run_id: str,
        device: torch.device,
        use_fp16: bool,
        logger: logging.Logger,
        cli_overrides: Optional[Dict[str, Any]] = None,
        mlm_checkpoint_used: Optional[str] = None,
    ) -> None:
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.train_eval_loader = train_eval_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.cfg = cfg
        self.dirs = dirs
        self.run_id = run_id
        self.device = device
        self.use_fp16 = use_fp16
        self.logger = logger
        self.cli_overrides = cli_overrides or {}
        self.mlm_checkpoint_used = mlm_checkpoint_used

        t_cfg = cfg["training"]
        self.epochs = int(t_cfg["epochs"])
        self.grad_accum = max(1, int(t_cfg.get("gradient_accumulation_steps", 1)))
        self.max_grad_norm = float(t_cfg.get("max_grad_norm", 1.0))
        self.patience = int(t_cfg.get("early_stopping_patience", 3))
        self.min_delta = float(t_cfg.get("early_stopping_min_delta", 0.0))
        self.lambda_mention = float(t_cfg.get("lambda_mention", 1.0))
        self.lambda_triplet = float(t_cfg.get("lambda_triplet", 1.0))
        self.seed = int(t_cfg["seed"])

        self.neg_sampling_cfg = t_cfg.get("imbalance", {}).get("negative_pair_sampling", {})
        self.neg_rng = random.Random(self.seed)

        # Optional class weights computed from training split ONLY
        self.mention_class_weights: Optional[torch.Tensor] = None
        self.triplet_class_weights: Optional[torch.Tensor] = None
        imb_cfg = t_cfg.get("imbalance", {})
        if bool(imb_cfg.get("use_class_weights", False)):
            m_counts, t_counts = _compute_train_class_counts(
                train_loader.dataset,
                max_span_width=self.model.max_span_width,
            )
            weights = summarize_class_counts_for_weights(
                mention_counts=m_counts,
                triplet_counts=t_counts,
                scheme=str(imb_cfg.get("weight_scheme", "sqrt_inv")),
                max_weight=float(imb_cfg.get("max_class_weight", 10.0)),
            )
            self.mention_class_weights = weights["mention"]
            self.triplet_class_weights = weights["triplet"]
            self.logger.info(
                "Enabled training-only class weights (%s) | mention=%s | triplet=%s",
                imb_cfg.get("weight_scheme", "sqrt_inv"),
                [round(float(x), 3) for x in self.mention_class_weights],
                [round(float(x), 3) for x in self.triplet_class_weights],
            )

        # Separate optimizer parameter groups for encoder and task heads
        encoder_lr = float(t_cfg["encoder_lr"])
        head_lr = float(t_cfg["head_lr"])
        weight_decay = float(t_cfg.get("weight_decay", 0.01))

        enc_params = [p for p in self.model.encoder_parameters() if p.requires_grad]
        head_params = [p for p in self.model.head_parameters() if p.requires_grad]
        param_groups = []
        if enc_params:
            param_groups.append({"params": enc_params, "lr": encoder_lr, "weight_decay": weight_decay})
        if head_params:
            param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
        self.optimizer = torch.optim.AdamW(param_groups)

        steps_per_epoch = max(1, math.ceil(len(self.train_loader) / self.grad_accum))
        self.total_steps = max(1, steps_per_epoch * self.epochs)
        warmup_steps = int(round(float(t_cfg.get("warmup_ratio", 0.10)) * self.total_steps))
        scheduler_name = str(t_cfg.get("scheduler", "linear")).lower()
        if scheduler_name == "cosine":
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer, warmup_steps, self.total_steps
            )
        else:
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer, warmup_steps, self.total_steps
            )

        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16)

        self.start_epoch = 1
        self.global_step = 0
        self.best_val_f1 = -1.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.learning_history: List[Dict[str, Any]] = []
        self.best_ckpt_dir: Optional[Path] = None

        # Resume support
        resume_from = t_cfg.get("resume_from_checkpoint")
        if resume_from:
            self.logger.info("Resuming training from checkpoint: %s", resume_from)
            payload = load_epoch_checkpoint(
                resume_from,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                map_location=self.device,
            )
            self.start_epoch = int(payload["epoch"]) + 1
            self.global_step = int(payload["global_step"])
            self.best_val_f1 = float(payload["best_val_f1"])
            self.best_epoch = int(payload["best_epoch"])
            self.patience_counter = int(payload["patience_counter"])
            self.learning_history = list(payload.get("learning_history", []))
            if self.best_epoch > 0:
                candidate = self.dirs["checkpoints_dir"] / f"epoch_{self.best_epoch:04d}"
                if candidate.is_dir():
                    self.best_ckpt_dir = candidate

        # Save resolved config snapshot for full reproducibility
        save_config(self.cfg, self.dirs["experiment_dir"] / "config.yaml")

    def _train_one_epoch(self, epoch: int) -> Dict[str, Any]:
        """Run one optimization epoch with gold-span injection enabled (training aid only)."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        tot_loss_sum = 0.0
        m_loss_sum = 0.0
        t_loss_sum = 0.0
        n_samples = 0

        gold_t_total = gold_t_retained = gold_t_injected = 0
        gold_o_total = gold_o_retained = gold_o_injected = 0

        # Track actual triplet-pair distributions before AND after gold injection
        before_inj_counts = {c: 0 for c in TRIPLET_CLASSES}
        after_inj_counts = {c: 0 for c in TRIPLET_CLASSES}

        for step, batch in enumerate(self.train_loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            word_ids = batch["word_ids"].to(self.device)
            word_counts = batch["word_counts"]
            samples: List[ASTESample] = batch["samples"]
            bs = len(samples)

            with torch.amp.autocast("cuda", enabled=self.use_fp16):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    word_ids=word_ids,
                    word_counts=word_counts,
                    gold_target_spans_batch=[s.gold_target_spans for s in samples],
                    gold_opinion_spans_batch=[s.gold_opinion_spans for s in samples],
                    gold_triplets_batch=[s.triplets for s in samples],
                    row_ids=[s.row_id for s in samples],
                    inject_gold=True,  # Training-only aid
                )
                losses = compute_batch_loss(
                    outputs=outputs,
                    lambda_mention=self.lambda_mention,
                    lambda_triplet=self.lambda_triplet,
                    mention_class_weights=self.mention_class_weights,
                    triplet_class_weights=self.triplet_class_weights,
                    negative_sampling_cfg=self.neg_sampling_cfg,
                    is_training=True,
                    rng=self.neg_rng,
                )
                scaled_loss = losses.total_loss / self.grad_accum

            if scaled_loss.requires_grad:
                self.scaler.scale(scaled_loss).backward()

            tot_loss_sum += float(losses.total_loss.item()) * bs
            m_loss_sum += float(losses.mention_loss.item()) * bs
            t_loss_sum += float(losses.triplet_loss.item()) * bs
            n_samples += bs

            # Track gold retention & before/after injection pair distributions
            for s, out in zip(samples, outputs):
                pr = out.pruning
                gold_t_total += pr.n_gold_targets_in_candidates
                gold_t_retained += pr.n_gold_targets_retained_before_injection
                gold_t_injected += pr.n_gold_targets_injected
                gold_o_total += pr.n_gold_opinions_in_candidates
                gold_o_retained += pr.n_gold_opinions_retained_before_injection
                gold_o_injected += pr.n_gold_opinions_injected

                # Before-injection pairs (ordinary Top-K only)
                topk_t_spans = [out.spans[i] for i in pr.topk_target_indices]
                topk_o_spans = [out.spans[i] for i in pr.topk_opinion_indices]
                _, pre_pair_spans, _ = build_candidate_pairs(
                    pr.topk_target_indices,
                    pr.topk_opinion_indices,
                    topk_t_spans,
                    topk_o_spans,
                )
                pre_labels = build_pair_labels(pre_pair_spans, s.triplets, device=torch.device("cpu"))
                for lbl in pre_labels.tolist():
                    before_inj_counts[TRIPLET_CLASSES[lbl]] += 1

                # After-injection pairs (actually used for triplet training loss)
                if out.triplet_labels is not None:
                    for lbl in out.triplet_labels.detach().cpu().tolist():
                        after_inj_counts[TRIPLET_CLASSES[lbl]] += 1

            if step % self.grad_accum == 0 or step == len(self.train_loader):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.global_step += 1

        denom = max(1, n_samples)
        t_rec = gold_t_retained / gold_t_total if gold_t_total > 0 else None
        o_rec = gold_o_retained / gold_o_total if gold_o_total > 0 else None

        return {
            "train_opt_total_loss": tot_loss_sum / denom,
            "train_opt_mention_loss": m_loss_sum / denom,
            "train_opt_triplet_loss": t_loss_sum / denom,
            "gold_t_total": gold_t_total,
            "gold_t_retained_before_injection": gold_t_retained,
            "gold_t_injected": gold_t_injected,
            "gold_t_pre_injection_recall": t_rec,
            "gold_o_total": gold_o_total,
            "gold_o_retained_before_injection": gold_o_retained,
            "gold_o_injected": gold_o_injected,
            "gold_o_pre_injection_recall": o_rec,
            "before_inj_pair_counts": before_inj_counts,
            "after_inj_pair_counts": after_inj_counts,
        }

    def _prune_old_checkpoints(self) -> None:
        keep_last = self.cfg.get("checkpointing", {}).get("keep_last_n_epochs")
        if keep_last is None:
            return
        keep_last = int(keep_last)
        ckpt_dirs = sorted(
            [p for p in self.dirs["checkpoints_dir"].glob("epoch_*") if p.is_dir()]
        )
        protected = {self.best_ckpt_dir} if self.best_ckpt_dir else set()
        removable = [p for p in ckpt_dirs[:-keep_last] if p not in protected] if keep_last > 0 else []
        for p in removable:
            shutil.rmtree(p, ignore_errors=True)

    def fit(self) -> Dict[str, Any]:
        """Run full training loop, validation selection, final test evaluation, and exports."""
        start_time = dt.datetime.now().isoformat()
        eval_cfg = self.cfg.get("evaluation", {})
        plot_cfg = self.cfg.get("plotting", {})
        ckpt_cfg = self.cfg.get("checkpointing", {})
        dpi = int(plot_cfg.get("dpi", 150))
        ap_name = str(eval_cfg.get("ap_average_metric_name", "AP"))

        self.logger.info(
            "Starting ASTE run_id=%s | seed=%d | W=%d | z=%.2f | epochs=%d | MLM=%s",
            self.run_id,
            self.seed,
            self.model.max_span_width,
            self.model.pruning_ratio,
            self.epochs,
            bool(self.mlm_checkpoint_used),
        )

        last_train_opt_dist_rows: List[Dict[str, Any]] = []
        best_val_eval_res: Optional[Dict[str, Any]] = None
        best_train_eval_res: Optional[Dict[str, Any]] = None

        for epoch in range(self.start_epoch, self.epochs + 1):
            opt_stats = self._train_one_epoch(epoch)

            # Separate injection-free training evaluation pass
            train_eval_res = None
            if bool(eval_cfg.get("evaluate_train_each_epoch", True)):
                train_eval_res = evaluate_split(
                    model=self.model,
                    dataloader=self.train_eval_loader,
                    device=self.device,
                    use_fp16=self.use_fp16,
                    split_name="train",
                    run_id=self.run_id,
                    seed=self.seed,
                    epoch=epoch,
                    lambda_mention=self.lambda_mention,
                    lambda_triplet=self.lambda_triplet,
                    mention_class_weights=self.mention_class_weights,
                    triplet_class_weights=self.triplet_class_weights,
                    ap_metric_name=ap_name,
                )

            # Validation evaluation (strictly no gold injection)
            val_res = evaluate_split(
                model=self.model,
                dataloader=self.val_loader,
                device=self.device,
                use_fp16=self.use_fp16,
                split_name="validation",
                run_id=self.run_id,
                seed=self.seed,
                epoch=epoch,
                lambda_mention=self.lambda_mention,
                lambda_triplet=self.lambda_triplet,
                mention_class_weights=self.mention_class_weights,
                triplet_class_weights=self.triplet_class_weights,
                ap_metric_name=ap_name,
            )

            val_f1 = val_res["end_to_end_metrics"]["micro_f1"]
            val_p = val_res["end_to_end_metrics"]["micro_precision"]
            val_r = val_res["end_to_end_metrics"]["micro_recall"]

            current_lr_enc = self.optimizer.param_groups[0]["lr"]
            current_lr_head = (
                self.optimizer.param_groups[1]["lr"]
                if len(self.optimizer.param_groups) > 1
                else current_lr_enc
            )

            hist_row = {
                "run_id": self.run_id,
                "seed": self.seed,
                "W": self.model.max_span_width,
                "z": self.model.pruning_ratio,
                "epoch": epoch,
                "global_step": self.global_step,
                "encoder_lr": current_lr_enc,
                "head_lr": current_lr_head,
                "train_opt_total_loss": round(opt_stats["train_opt_total_loss"], 6),
                "train_opt_mention_loss": round(opt_stats["train_opt_mention_loss"], 6),
                "train_opt_triplet_loss": round(opt_stats["train_opt_triplet_loss"], 6),
                "train_opt_gold_target_pre_inj_recall": (
                    "NA" if opt_stats["gold_t_pre_injection_recall"] is None else round(opt_stats["gold_t_pre_injection_recall"], 6)
                ),
                "train_opt_gold_target_injected": opt_stats["gold_t_injected"],
                "train_opt_gold_opinion_pre_inj_recall": (
                    "NA" if opt_stats["gold_o_pre_injection_recall"] is None else round(opt_stats["gold_o_pre_injection_recall"], 6)
                ),
                "train_opt_gold_opinion_injected": opt_stats["gold_o_injected"],
                "train_eval_total_loss": (
                    round(train_eval_res["losses"]["total_loss"], 6) if train_eval_res else "NA"
                ),
                "train_eval_mention_loss": (
                    round(train_eval_res["losses"]["mention_loss"], 6) if train_eval_res else "NA"
                ),
                "train_eval_triplet_loss": (
                    round(train_eval_res["losses"]["triplet_loss"], 6) if train_eval_res else "NA"
                ),
                "train_eval_mention_fg_macro_f1": (
                    round(train_eval_res["mention_metrics"]["foreground_macro_f1"], 6)
                    if train_eval_res and train_eval_res["mention_metrics"]["foreground_macro_f1"] is not None
                    else "NA"
                ),
                "train_eval_triplet_valid_macro_f1": (
                    round(train_eval_res["triplet_pair_metrics"]["foreground_macro_f1"], 6)
                    if train_eval_res and train_eval_res["triplet_pair_metrics"]["foreground_macro_f1"] is not None
                    else "NA"
                ),
                "train_eval_e2e_micro_f1": (
                    round(train_eval_res["end_to_end_metrics"]["micro_f1"], 6)
                    if train_eval_res
                    else "NA"
                ),
                "val_total_loss": round(val_res["losses"]["total_loss"], 6),
                "val_mention_loss": round(val_res["losses"]["mention_loss"], 6),
                "val_triplet_loss": round(val_res["losses"]["triplet_loss"], 6),
                "val_mention_fg_macro_f1": (
                    round(val_res["mention_metrics"]["foreground_macro_f1"], 6)
                    if val_res["mention_metrics"]["foreground_macro_f1"] is not None
                    else "NA"
                ),
                "val_triplet_valid_macro_f1": (
                    round(val_res["triplet_pair_metrics"]["foreground_macro_f1"], 6)
                    if val_res["triplet_pair_metrics"]["foreground_macro_f1"] is not None
                    else "NA"
                ),
                "val_e2e_micro_precision": round(val_p, 6),
                "val_e2e_micro_recall": round(val_r, 6),
                "val_e2e_micro_f1": round(val_f1, 6),
                "val_gold_pair_survival_rate": (
                    round(val_res["span_pool_metrics"]["gold_pair_survival_rate"], 6)
                    if val_res["span_pool_metrics"]["gold_pair_survival_rate"] is not None
                    else "NA"
                ),
            }
            self.learning_history.append(hist_row)

            # Save learning_history.csv after every epoch
            hist_df = pd.DataFrame(self.learning_history)
            hist_df.to_csv(self.dirs["metrics_dir"] / "learning_history.csv", index=False, encoding="utf-8-sig")

            # Track best validation exact-triplet micro-F1
            improved = val_f1 > (self.best_val_f1 + self.min_delta)
            if improved or self.best_epoch == 0:
                self.best_val_f1 = val_f1
                self.best_epoch = epoch
                self.patience_counter = 0
                best_val_eval_res = val_res
                best_train_eval_res = train_eval_res
                # Snapshot training optimization pair distributions (before & after injection)
                base_meta = {
                    "split": "train",
                    "run_id": self.run_id,
                    "seed": self.seed,
                    "W": self.model.max_span_width,
                    "z": self.model.pruning_ratio,
                    "epoch": epoch,
                    "eval_mode": "optimization_pass",
                    "module": "triplet_pair",
                }
                last_train_opt_dist_rows = build_distribution_rows(
                    opt_stats["before_inj_pair_counts"],
                    TRIPLET_CLASSES,
                    dict(base_meta, gold_injection_enabled=False, injection_status="before_gold_injection"),
                    distribution_kind="gold_candidates",
                ) + build_distribution_rows(
                    opt_stats["after_inj_pair_counts"],
                    TRIPLET_CLASSES,
                    dict(base_meta, gold_injection_enabled=True, injection_status="after_gold_injection"),
                    distribution_kind="gold_candidates",
                )
            else:
                self.patience_counter += 1

            # Save resumable per-epoch checkpoint
            if bool(ckpt_cfg.get("save_every_epoch", True)):
                ckpt_path = save_epoch_checkpoint(
                    ckpt_dir=self.dirs["checkpoints_dir"],
                    epoch=epoch,
                    global_step=self.global_step,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    best_val_f1=self.best_val_f1,
                    best_epoch=self.best_epoch,
                    patience_counter=self.patience_counter,
                    learning_history=self.learning_history,
                    cfg=self.cfg,
                )
                if improved or self.best_ckpt_dir is None:
                    self.best_ckpt_dir = ckpt_path
                self._prune_old_checkpoints()

            self.logger.info(
                "Epoch %d/%d | train_opt_loss=%.4f (t_inj=%d, o_inj=%d) | val_loss=%.4f | "
                "val_E2E_F1=%.4f (P=%.4f R=%.4f) | best_F1=%.4f (ep %d) | patience=%d/%d",
                epoch,
                self.epochs,
                opt_stats["train_opt_total_loss"],
                opt_stats["gold_t_injected"],
                opt_stats["gold_o_injected"],
                val_res["losses"]["total_loss"],
                val_f1,
                val_p,
                val_r,
                self.best_val_f1,
                self.best_epoch,
                self.patience_counter,
                self.patience,
            )

            if self.patience_counter >= self.patience:
                self.logger.info("Early stopping triggered at epoch %d (patience=%d).", epoch, self.patience)
                break

        # Reload best validation checkpoint BEFORE final evaluation & test evaluation
        if self.best_ckpt_dir is not None and self.best_ckpt_dir.is_dir():
            self.logger.info(
                "Restoring best validation checkpoint (epoch %d, val E2E F1=%.4f) from %s",
                self.best_epoch,
                self.best_val_f1,
                self.best_ckpt_dir,
            )
            load_epoch_checkpoint(self.best_ckpt_dir, model=self.model, map_location=self.device, restore_rng=False)

        # Re-run injection-free evaluations on best checkpoint for consistent final artifacts
        eval_results: List[Dict[str, Any]] = []
        if best_train_eval_res is None:
            best_train_eval_res = evaluate_split(
                model=self.model,
                dataloader=self.train_eval_loader,
                device=self.device,
                use_fp16=self.use_fp16,
                split_name="train",
                run_id=self.run_id,
                seed=self.seed,
                epoch=self.best_epoch,
                lambda_mention=self.lambda_mention,
                lambda_triplet=self.lambda_triplet,
                mention_class_weights=self.mention_class_weights,
                triplet_class_weights=self.triplet_class_weights,
                ap_metric_name=ap_name,
            )
        eval_results.append(best_train_eval_res)

        if best_val_eval_res is None:
            best_val_eval_res = evaluate_split(
                model=self.model,
                dataloader=self.val_loader,
                device=self.device,
                use_fp16=self.use_fp16,
                split_name="validation",
                run_id=self.run_id,
                seed=self.seed,
                epoch=self.best_epoch,
                lambda_mention=self.lambda_mention,
                lambda_triplet=self.lambda_triplet,
                mention_class_weights=self.mention_class_weights,
                triplet_class_weights=self.triplet_class_weights,
                ap_metric_name=ap_name,
            )
        eval_results.append(best_val_eval_res)

        # Test set evaluated ONCE using validation-selected best checkpoint
        test_res = None
        if self.test_loader is not None and bool(eval_cfg.get("run_test_after_training", True)):
            self.logger.info("Evaluating held-out TEST set using best validation checkpoint (epoch %d).", self.best_epoch)
            test_res = evaluate_split(
                model=self.model,
                dataloader=self.test_loader,
                device=self.device,
                use_fp16=self.use_fp16,
                split_name="test",
                run_id=self.run_id,
                seed=self.seed,
                epoch=self.best_epoch,
                lambda_mention=self.lambda_mention,
                lambda_triplet=self.lambda_triplet,
                mention_class_weights=self.mention_class_weights,
                triplet_class_weights=self.triplet_class_weights,
                ap_metric_name=ap_name,
                collect_predictions=bool(eval_cfg.get("save_predictions", True)),
            )
            eval_results.append(test_res)
            self.logger.info(
                "TEST E2E exact-triplet | P=%.4f | R=%.4f | F1=%.4f | gold_pair_survival=%s",
                test_res["end_to_end_metrics"]["micro_precision"],
                test_res["end_to_end_metrics"]["micro_recall"],
                test_res["end_to_end_metrics"]["micro_f1"],
                test_res["span_pool_metrics"]["gold_pair_survival_rate"],
            )

        # Export all required metric CSVs & paired confusion-matrix figures
        generate_plots = bool(plot_cfg.get("enabled", True))
        export_evaluation_artifacts(
            eval_results=eval_results,
            metrics_dir=self.dirs["metrics_dir"],
            plots_dir=self.dirs["plots_dir"],
            train_opt_pair_dist_rows=last_train_opt_dist_rows,
            dpi=dpi,
            generate_plots=generate_plots and bool(plot_cfg.get("generate_confusion_matrices", True)),
        )

        # Learning curves plot
        hist_df = pd.DataFrame(self.learning_history)
        if generate_plots and bool(plot_cfg.get("generate_learning_curves", True)):
            plot_learning_curves(
                hist_df,
                save_path=self.dirs["plots_dir"] / "learning_curves.png",
                best_epoch=self.best_epoch,
                dpi=dpi,
            )

        # Topic EDA CSVs + combined two-panel aligned figure
        eda_tables = export_topic_eda_csvs(
            csv_path=self.cfg["paths"]["raw_csv"],
            out_dir=self.dirs["metrics_dir"],
            missing_topic_label=self.cfg["split"].get("missing_topic_label", "Missing topic"),
        )
        if generate_plots and bool(plot_cfg.get("generate_topic_eda", True)):
            plot_topic_eda(
                eda_tables["topic_comments"],
                eda_tables["topic_triplet_sentiments"],
                save_path=self.dirs["plots_dir"] / "topic_eda.png",
                dpi=dpi,
            )

        end_time = dt.datetime.now().isoformat()
        run_metadata = {
            "run_id": self.run_id,
            "start_time": start_time,
            "end_time": end_time,
            "seed": self.seed,
            "encoder_name": self.cfg["model"]["encoder_name"],
            "tokenizer_name": self.cfg["model"]["tokenizer_name"],
            "mlm_enabled": bool(self.mlm_checkpoint_used),
            "mlm_checkpoint_used": self.mlm_checkpoint_used,
            "W": self.model.max_span_width,
            "z": self.model.pruning_ratio,
            "best_epoch": self.best_epoch,
            "best_val_exact_triplet_micro_f1": round(self.best_val_f1, 6),
            "test_exact_triplet_micro_f1": (
                round(test_res["end_to_end_metrics"]["micro_f1"], 6) if test_res else None
            ),
            "test_exact_triplet_micro_precision": (
                round(test_res["end_to_end_metrics"]["micro_precision"], 6) if test_res else None
            ),
            "test_exact_triplet_micro_recall": (
                round(test_res["end_to_end_metrics"]["micro_recall"], 6) if test_res else None
            ),
            "cli_overrides": self.cli_overrides,
            "max_subword_length": self.cfg["model"]["max_subword_length"],
        }
        save_json(run_metadata, self.dirs["experiment_dir"] / "run_metadata.json")

        # Promote to top-level best_model/, metrics/, plots/ if best validation F1 overall
        if bool(ckpt_cfg.get("save_best_model", True)):
            promoted = _should_promote_to_global_best(self.dirs["best_model_dir"], self.best_val_f1)
            if promoted:
                self.model.save_inference_artifact(self.dirs["best_model_dir"], metadata=run_metadata)
                self.tokenizer.save_pretrained(self.dirs["best_model_dir"] / "tokenizer")
                _copy_dir_contents(self.dirs["metrics_dir"], self.dirs["top_metrics_dir"])
                _copy_dir_contents(self.dirs["plots_dir"], self.dirs["top_plots_dir"])
                self.logger.info(
                    "Promoted run %s (val E2E F1=%.4f) to top-level best_model/, metrics/, plots/",
                    self.run_id,
                    self.best_val_f1,
                )
            else:
                self.logger.info(
                    "Run %s (val E2E F1=%.4f) saved under experiments/%s; existing global best_model/ retained.",
                    self.run_id,
                    self.best_val_f1,
                    self.run_id,
                )

        return run_metadata
