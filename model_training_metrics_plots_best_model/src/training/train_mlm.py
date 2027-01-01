"""Optional Domain-Adaptive Pretraining (MLM) using training-split comment_text ONLY.

Strict anti-leakage guarantee:
- Reads ONLY data/splits/train.csv (never validation.csv or test.csv).
- Uses dynamic masking via Hugging Face DataCollatorForLanguageModeling.
- Saves the adapted encoder checkpoint and MLM configuration for reproducibility.
- Passes the adapted encoder path to the standard ASTE training pipeline (does NOT
  freeze the encoder or duplicate ASTE model/training code).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from src.data.load_annotations import load_raw_csv
from src.utils import (
    is_missing_value,
    load_config,
    resolve_device_and_precision,
    save_json,
    set_seed,
    setup_logging,
)


class _MLMTextDataset(Dataset):
    """Unlabeled comment_text dataset tokenized for dynamic MLM masking."""

    def __init__(self, texts: List[str], tokenizer: Any, max_seq_length: int) -> None:
        self.encodings: List[Dict[str, List[int]]] = []
        for text in texts:
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_seq_length,
                add_special_tokens=True,
                return_attention_mask=True,
            )
            if len(enc["input_ids"]) >= 3:  # Need at least [CLS], token, [SEP]
                self.encodings.append(
                    {
                        "input_ids": enc["input_ids"],
                        "attention_mask": enc["attention_mask"],
                    }
                )

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.encodings[idx]


def run_mlm_pretraining(
    cfg: Dict[str, Any],
    save_dir: str | Path,
) -> Path:
    """Run MLM domain-adaptive pretraining on the training split and save encoder checkpoint."""
    mlm_cfg = cfg["mlm"]
    model_cfg = cfg["model"]
    paths = cfg["paths"]

    logger = setup_logging("aste.mlm", level=cfg.get("logging", {}).get("level", "INFO"))

    seed = int(mlm_cfg.get("seed", cfg["training"]["seed"]))
    set_seed(seed)

    train_csv = Path(paths["train_csv"])
    if not train_csv.is_file():
        raise FileNotFoundError(
            f"Training split not found at {train_csv}. Run topic-stratified split before MLM."
        )

    # STRICTLY load training partition only (never validation or test)
    logger.info("MLM corpus source: %s (training split comment_text ONLY)", train_csv)
    train_df = load_raw_csv(train_csv)
    texts = [
        str(t) for t in train_df["comment_text"].tolist() if not is_missing_value(t)
    ]
    logger.info("Loaded %d non-empty training comments for MLM pretraining", len(texts))

    if len(texts) == 0:
        raise ValueError("No non-empty training comments available for MLM.")

    encoder_name = model_cfg["encoder_name"]
    tokenizer_name = model_cfg["tokenizer_name"]
    max_seq_len = int(mlm_cfg.get("max_seq_length", model_cfg["max_subword_length"]))
    epochs = int(mlm_cfg.get("epochs", 5))
    batch_size = int(mlm_cfg.get("batch_size", 16))
    grad_accum = max(1, int(mlm_cfg.get("gradient_accumulation_steps", 1)))
    lr = float(mlm_cfg.get("learning_rate", 5e-5))
    weight_decay = float(mlm_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(mlm_cfg.get("warmup_ratio", 0.10))
    mlm_prob = float(mlm_cfg.get("mlm_probability", 0.15))

    device, use_fp16, device_desc = resolve_device_and_precision(
        fp16_requested=bool(mlm_cfg.get("fp16", True))
    )
    logger.info("MLM device & precision: %s", device_desc)

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        use_fast=bool(model_cfg.get("use_fast_tokenizer", True)),
    )
    mlm_model = AutoModelForMaskedLM.from_pretrained(encoder_name)
    mlm_model.to(device)

    dataset = _MLMTextDataset(texts, tokenizer=tokenizer, max_seq_length=max_seq_len)
    # Dynamic masking collator re-masks tokens fresh every epoch
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_prob,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=int(cfg["training"].get("num_workers", 0)),
    )

    optimizer = torch.optim.AdamW(mlm_model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(dataloader) / grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(round(warmup_ratio * total_steps))

    scheduler_type = str(cfg["training"].get("scheduler", "linear")).lower()
    if scheduler_type == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    epoch_logs: List[Dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        mlm_model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(dataloader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_fp16):
                out = mlm_model(**batch)
                loss = out.loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(out.loss.item())
            n_batches += 1

            if step % grad_accum == 0 or step == len(dataloader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    mlm_model.parameters(),
                    float(cfg["training"].get("max_grad_norm", 1.0)),
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        avg_loss = running_loss / max(1, n_batches)
        epoch_logs.append({"epoch": epoch, "mlm_loss": round(avg_loss, 6)})
        logger.info("MLM epoch %d/%d | loss=%.4f", epoch, epochs, avg_loss)

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save adapted base encoder + tokenizer in standard HF format so AutoModel loads it cleanly
    mlm_model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    save_json(
        {
            "base_encoder": encoder_name,
            "tokenizer_name": tokenizer_name,
            "corpus_source": str(train_csv),
            "num_training_comments": len(dataset),
            "validation_or_test_used": False,
            "mlm_config": {
                "epochs": epochs,
                "batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "learning_rate": lr,
                "weight_decay": weight_decay,
                "warmup_ratio": warmup_ratio,
                "max_seq_length": max_seq_len,
                "mlm_probability": mlm_prob,
                "dynamic_masking": True,
                "seed": seed,
            },
            "epoch_losses": epoch_logs,
        },
        out_dir / "mlm_metadata.json",
    )
    logger.info("Saved MLM-adapted checkpoint to %s", out_dir)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run standalone optional MLM domain-adaptive pretraining on train split only."
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--save-dir", type=str, default="aste_outputs/checkpoints/mlm_standalone")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--mlm-probability", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["mlm"]["epochs"] = args.epochs
    if args.lr is not None:
        cfg["mlm"]["learning_rate"] = args.lr
    if args.batch_size is not None:
        cfg["mlm"]["batch_size"] = args.batch_size
    if args.max_seq_length is not None:
        cfg["mlm"]["max_seq_length"] = args.max_seq_length
    if args.mlm_probability is not None:
        cfg["mlm"]["mlm_probability"] = args.mlm_probability

    run_mlm_pretraining(cfg, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
