"""Shared constants, configuration helpers, seeding, device detection, and logging."""

from __future__ import annotations

import copy
import datetime as dt
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Canonical label definitions (kept consistent across models, losses, eval)
# ---------------------------------------------------------------------------
MENTION_CLASSES: List[str] = ["Target", "Opinion", "Invalid"]
MENTION_LABEL2ID: Dict[str, int] = {name: idx for idx, name in enumerate(MENTION_CLASSES)}
MENTION_ID2LABEL: Dict[int, str] = {idx: name for idx, name in enumerate(MENTION_CLASSES)}

TRIPLET_CLASSES: List[str] = ["Pos", "Neg", "Neu", "Invalid"]
TRIPLET_LABEL2ID: Dict[str, int] = {name: idx for idx, name in enumerate(TRIPLET_CLASSES)}
TRIPLET_ID2LABEL: Dict[int, str] = {idx: name for idx, name in enumerate(TRIPLET_CLASSES)}

VALID_SENTIMENTS: Tuple[str, ...] = ("Pos", "Neg", "Neu")
REQUIRED_CSV_COLUMNS: Tuple[str, ...] = (
    "comment_id",
    "comment_text",
    "annotation",
    "post_id",
    "post_url",
    "topic",
)


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------
def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration file must parse to a dict: {path}")
    return cfg


def save_config(cfg: Dict[str, Any], path: str | Path) -> Path:
    """Write a resolved configuration snapshot to YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
    return out_path


def set_nested_value(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set a nested dictionary key using dot notation (e.g. 'model.max_span_width')."""
    keys = dotted_key.split(".")
    cursor = cfg
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[keys[-1]] = value


def apply_overrides(
    cfg: Dict[str, Any],
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return a deep-copied config with non-None overrides applied, plus the override map."""
    resolved = copy.deepcopy(cfg)
    applied: Dict[str, Any] = {}
    if not overrides:
        return resolved, applied
    for key, value in overrides.items():
        if value is not None:
            set_nested_value(resolved, key, value)
            applied[key] = value
    return resolved, applied


def parse_value_auto(raw: str) -> Any:
    """Parse a CLI override string using YAML scalar rules."""
    return yaml.safe_load(raw)


def parse_cli_set_overrides(items: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Parse repeatable --set key=value overrides into a dict."""
    result: Dict[str, Any] = {}
    if not items:
        return result
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected key=value.")
        k, v = item.split("=", 1)
        result[k.strip()] = parse_value_auto(v.strip())
    return result


# ---------------------------------------------------------------------------
# Reproducibility / RNG state
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_rng_state() -> Dict[str, Any]:
    """Capture full RNG state for resumable checkpointing."""
    import torch

    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    """Restore RNG state captured by get_rng_state()."""
    if not state:
        return
    import torch

    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        torch.set_rng_state(state["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8))
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        try:
            cuda_states = [s.detach().to(device="cpu", dtype=torch.uint8) for s in state["torch_cuda"]]
            torch.cuda.set_rng_state_all(cuda_states)
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------
# Device & precision detection (Colab T4 FP16 friendly + CPU fallback)
# ---------------------------------------------------------------------------
def resolve_device_and_precision(fp16_requested: bool = True) -> Tuple[Any, bool, str]:
    """Detect available device and decide whether CUDA FP16 AMP should be active.

    Returns:
        (torch.device, use_fp16, description_string)
    """
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        use_fp16 = bool(fp16_requested)
        mode = "FP16 AMP" if use_fp16 else "FP32"
        desc = f"CUDA ({gpu_name}) | {mode}"
        return device, use_fp16, desc

    device = torch.device("cpu")
    desc = "CPU | FP32 (FP16 AMP disabled on CPU)"
    return device, False, desc


# ---------------------------------------------------------------------------
# Run IDs, directories, JSON helpers, logging
# ---------------------------------------------------------------------------
def generate_run_id(prefix: str = "dziribert_aste", seed: Optional[int] = None) -> str:
    """Generate a unique timestamped run identifier."""
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_part = f"_s{seed}" if seed is not None else ""
    return f"{prefix}_{ts}{seed_part}"


def ensure_run_directories(output_root: str | Path, run_id: str) -> Dict[str, Path]:
    """Create standard output hierarchy for an experiment run."""
    root = Path(output_root)
    exp_dir = root / "experiments" / run_id
    ckpt_dir = root / "checkpoints" / run_id
    best_model_dir = root / "best_model"
    top_metrics_dir = root / "metrics"
    top_plots_dir = root / "plots"

    dirs = {
        "output_root": root,
        "experiment_dir": exp_dir,
        "logs_dir": exp_dir / "logs",
        "metrics_dir": exp_dir / "metrics",
        "plots_dir": exp_dir / "plots",
        "checkpoints_dir": ckpt_dir,
        "best_model_dir": best_model_dir,
        "top_metrics_dir": top_metrics_dir,
        "top_plots_dir": top_plots_dir,
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def save_json(data: Dict[str, Any], path: str | Path) -> Path:
    """Save JSON file with UTF-8 encoding."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)
    return out


def load_json(path: str | Path) -> Dict[str, Any]:
    """Load JSON file with UTF-8 encoding."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def setup_logging(
    name: str = "aste",
    level: str = "INFO",
    log_file: Optional[str | Path] = None,
) -> logging.Logger:
    """Configure console (and optional file) logging without duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def format_span_text(words: List[str], start: int, end: int) -> str:
    """Reconstruct exact whitespace-joined text for inclusive word span [start, end]."""
    return " ".join(words[start : end + 1])


def is_missing_value(val: Any) -> bool:
    """Return True if value is None, NaN, pandas NA, or blank whitespace."""
    if val is None:
        return True
    try:
        import pandas as pd

        if bool(pd.isna(val)):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(val, float) and np.isnan(val):
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False
