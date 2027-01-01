"""Run data validation, topic-stratified split, and export Topic EDA CSVs + combined figure."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.split_dataset import split_dataset
from src.data.validate_data import validate_dataset
from src.evaluation.distributions import export_topic_eda_csvs
from src.evaluation.plots import plot_topic_eda
from src.utils import load_config, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw CSV, split by topic, and plot Topic EDA.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--skip-tokenizer", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logging("aste.eda", level=cfg.get("logging", {}).get("level", "INFO"))

    validate_dataset(cfg, skip_tokenizer=args.skip_tokenizer)
    split_dataset(cfg)

    out_root = Path(cfg["paths"]["output_root"])
    metrics_dir = out_root / "metrics"
    plots_dir = out_root / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    missing_label = str(cfg["split"].get("missing_topic_label", "Missing topic"))
    tables = export_topic_eda_csvs(cfg["paths"]["raw_csv"], metrics_dir, missing_topic_label=missing_label)
    eda_path = plot_topic_eda(
        tables["topic_comments"],
        tables["topic_triplet_sentiments"],
        save_path=plots_dir / "topic_eda.png",
        dpi=int(cfg.get("plotting", {}).get("dpi", 150)),
    )
    logger.info("Saved Topic EDA CSVs to %s and figure to %s", metrics_dir, eda_path)


if __name__ == "__main__":
    main()
