"""Main CLI entry point for ASTE training (with or without optional MLM pretraining).

Default workflow (skips MLM):
    python -m src.training.train_aste

Optional MLM workflow (runs MLM on train split only, then initializes ASTE encoder from it):
    python -m src.training.train_aste --with-mlm
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.dataset import ASTEDataset, make_aste_collate_fn
from src.data.split_dataset import split_dataset
from src.data.validate_data import validate_dataset
from src.models.aste_model import DziriBERTASTEModel
from src.training.train_mlm import run_mlm_pretraining
from src.training.trainer import ASTETrainer
from src.utils import (
    apply_overrides,
    ensure_run_directories,
    generate_run_id,
    load_config,
    parse_cli_set_overrides,
    resolve_device_and_precision,
    set_seed,
    setup_logging,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DziriBERT span-based ASTE model (direct fine-tuning by default)."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to root config.yaml")
    parser.add_argument(
        "--with-mlm",
        action="store_true",
        help="Enable optional domain-adaptive MLM pretraining on training-split text only before ASTE.",
    )
    parser.add_argument("--output-root", type=str, default=None, help="Override aste_outputs/ path (e.g. Drive)")
    parser.add_argument("--run-id", type=str, default=None, help="Explicit run_id (unique per experiment)")
    parser.add_argument("--seed", type=int, default=None, help="Override training random seed")
    parser.add_argument("--epochs", type=int, default=None, help="Override max training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size")
    parser.add_argument("--encoder-lr", type=float, default=None, help="Override encoder learning rate")
    parser.add_argument("--head-lr", type=float, default=None, help="Override head learning rate")
    parser.add_argument("--max-span-width", type=int, default=None, help="Override span width W")
    parser.add_argument("--pruning-ratio", type=float, default=None, help="Override pruning ratio z")
    parser.add_argument("--max-length", type=int, default=None, help="Override max subword length")
    parser.add_argument("--resume-from", type=str, default=None, help="Resume from checkpoint directory")
    parser.add_argument(
        "--set",
        dest="extra_overrides",
        action="append",
        default=None,
        help="Arbitrary dotted override, e.g. --set training.imbalance.use_class_weights=true",
    )
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="Re-run data validation and topic-stratified split before training (if splits missing, runs automatically).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_cfg = load_config(args.config)

    overrides: Dict[str, Any] = {
        "paths.output_root": args.output_root,
        "training.run_id": args.run_id,
        "training.seed": args.seed,
        "training.epochs": args.epochs,
        "training.batch_size": args.batch_size,
        "training.encoder_lr": args.encoder_lr,
        "training.head_lr": args.head_lr,
        "model.max_span_width": args.max_span_width,
        "model.pruning_ratio": args.pruning_ratio,
        "model.max_subword_length": args.max_length,
        "training.resume_from_checkpoint": args.resume_from,
        "mlm.enabled": True if args.with_mlm else None,
    }
    overrides.update(parse_cli_set_overrides(args.extra_overrides))
    cfg, applied_overrides = apply_overrides(raw_cfg, overrides)

    seed = int(cfg["training"]["seed"])
    set_seed(seed)

    prefix = str(cfg["training"].get("run_name", "dziribert_aste"))
    if cfg["mlm"].get("enabled", False) and "mlm" not in prefix:
        prefix = f"{prefix}_mlm"
    run_id = cfg["training"].get("run_id") or generate_run_id(prefix=prefix, seed=seed)
    cfg["training"]["run_id"] = run_id

    dirs = ensure_run_directories(cfg["paths"]["output_root"], run_id)
    log_file = dirs["logs_dir"] / "train.log" if cfg.get("logging", {}).get("log_to_file", True) else None
    logger = setup_logging("aste.train", level=cfg.get("logging", {}).get("level", "INFO"), log_file=log_file)

    device, use_fp16, device_desc = resolve_device_and_precision(
        fp16_requested=bool(cfg["training"].get("fp16", True))
    )
    logger.info("Detected device & precision: %s", device_desc)
    if applied_overrides:
        logger.info("CLI overrides applied: %s", applied_overrides)

    # Ensure splits exist (run validation + topic-stratified split first if needed)
    train_csv = Path(cfg["paths"]["train_csv"])
    val_csv = Path(cfg["paths"]["validation_csv"])
    test_csv = Path(cfg["paths"]["test_csv"])
    if args.prepare_data or not (train_csv.is_file() and val_csv.is_file() and test_csv.is_file()):
        logger.info("Preparing validated data and topic-stratified splits...")
        validate_dataset(cfg)
        split_dataset(cfg)

    # Optional MLM domain-adaptive pretraining stage (skipped by default)
    encoder_source = cfg["model"]["encoder_name"]
    mlm_checkpoint_used: Optional[str] = None
    if bool(cfg["mlm"].get("enabled", False)) and not cfg["training"].get("resume_from_checkpoint"):
        mlm_save_dir = cfg["mlm"].get("save_dir") or str(dirs["checkpoints_dir"] / "mlm_encoder")
        logger.info("Running optional MLM pretraining stage (train split ONLY) -> %s", mlm_save_dir)
        adapted_path = run_mlm_pretraining(cfg, save_dir=mlm_save_dir)
        encoder_source = str(adapted_path)
        mlm_checkpoint_used = str(adapted_path)
    else:
        logger.info("Skipping MLM stage (standard direct ASTE fine-tuning from %s).", encoder_source)

    # Load tokenizer (vocabulary unchanged)
    tokenizer_name = cfg["model"]["tokenizer_name"]
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        use_fast=bool(cfg["model"].get("use_fast_tokenizer", True)),
    )
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    max_len = int(cfg["model"]["max_subword_length"])
    missing_label = str(cfg["split"].get("missing_topic_label", "Missing topic"))
    allow_invalid = bool(cfg["training"].get("drop_invalid_rows_for_training", False))

    logger.info("Loading train/validation/test datasets from %s", cfg["paths"]["splits_dir"])
    train_ds = ASTEDataset(train_csv, tokenizer, max_len, missing_label, allow_invalid_annotations=allow_invalid)
    val_ds = ASTEDataset(val_csv, tokenizer, max_len, missing_label, allow_invalid_annotations=allow_invalid)
    test_ds = ASTEDataset(test_csv, tokenizer, max_len, missing_label, allow_invalid_annotations=allow_invalid)

    collate_fn = make_aste_collate_fn(pad_token_id)
    batch_size = int(cfg["training"]["batch_size"])
    eval_batch_size = int(cfg["training"].get("eval_batch_size", max(batch_size, 16)))
    num_workers = int(cfg["training"].get("num_workers", 0))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=num_workers)
    train_eval_loader = DataLoader(train_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)

    m_cfg = cfg["model"]
    model = DziriBERTASTEModel(
        encoder_name=encoder_source,
        max_span_width=int(m_cfg["max_span_width"]),
        width_embedding_dim=int(m_cfg["width_embedding_dim"]),
        distance_embedding_dim=int(m_cfg["distance_embedding_dim"]),
        max_distance_bucket=int(m_cfg["max_distance_bucket"]),
        mention_hidden_dim=int(m_cfg["mention_hidden_dim"]),
        triplet_hidden_dim=int(m_cfg["triplet_hidden_dim"]),
        activation=str(m_cfg.get("activation", "gelu")),
        dropout=float(m_cfg.get("dropout", 0.2)),
        pruning_ratio=float(m_cfg["pruning_ratio"]),
        freeze_encoder=bool(m_cfg.get("freeze_encoder", False)),
    )
    logger.info(
        "Initialized DziriBERTASTEModel | encoder=%s | hidden_size=%d | W=%d | z=%.2f",
        encoder_source,
        model.hidden_size,
        model.max_span_width,
        model.pruning_ratio,
    )

    trainer = ASTETrainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        dirs=dirs,
        run_id=run_id,
        device=device,
        use_fp16=use_fp16,
        logger=logger,
        cli_overrides=applied_overrides,
        mlm_checkpoint_used=mlm_checkpoint_used,
    )
    metadata = trainer.fit()
    logger.info("Finished run %s | best_epoch=%d | val_F1=%.4f | test_F1=%s",
                metadata["run_id"],
                metadata["best_epoch"],
                metadata["best_val_exact_triplet_micro_f1"],
                metadata["test_exact_triplet_micro_f1"])


if __name__ == "__main__":
    main()
