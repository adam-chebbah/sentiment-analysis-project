# Project Overview

This project implements an Aspect Sentiment Triplet Extraction (ASTE) system for analyzing Algerian Darija Facebook comments about Chinese cars in Algeria. Its objective is to identify opinion targets (aspects), their corresponding opinion expressions, and the sentiment associated with each target–opinion pair (Positive, Negative, or Neutral).

The system uses DziriBERT as its contextual encoder and a span-based architecture consisting of a mention extraction module, candidate pruning, and a triplet classification module. The project covers data preparation, annotation, model training, evaluation, and error analysis.

---

## Folder Hierarchy

```text
sentiment-analysis-project/
├── all_comments_with-and-without-triplets.csv   # Original full dataset (with & without triplets)
├── aste.ipynb                                   # Google Colab notebook (mount, split, train, zip, test)
├── inference.py                                 # Local inference script for testing comments
├── README.md
├── .gitignore
├── data_collection_annotation_preprocessing/    # Data pipeline before model training
│   ├── Data_collection/                         # Scraper (adapted from GitHub), DB & post/comment scripts
│   ├── Data_annotation/                         # LLM annotation prompt (prmpt.txt) & annotated comments
│   ├── Data_exploration/                        # EDA notebook, script, plots & full dataset copy
│   └── Data_preprocessing/                      # Cleaning/verification notebooks & intermediate CSVs
└── model_training_metrics_plots_best_model/     # Self-contained training & evaluation package
    ├── full_comments.csv                        # Filtered dataset (comments with triplets only)
    ├── config.yaml                              # Default hyperparameters & paths
    ├── requirements.txt                         # Python dependencies
    ├── data/                                    # Processed validation reports & train/val/test splits
    ├── src/                                     # Data, models, training, evaluation & inference modules
    └── aste_outputs/                            # Saved best_model, metrics, plots & experiment logs
```

---

## Main Folders & Dataset Note

- **`data_collection_annotation_preprocessing/`**: End-to-end data preparation prior to modeling. Comments were collected using a scraper from a public GitHub repository with refinements to the collected comment fields (`Data_collection/`), annotated using an LLM with a structured prompt (`Data_annotation/prmpt.txt`), explored (`Data_exploration/`), and cleaned/verified (`Data_preprocessing/`).
- **`model_training_metrics_plots_best_model/`**: Contains the training dataset (`full_comments.csv`), configuration (`config.yaml`), source code (`src/`), generated splits (`data/`), and training artifacts (`aste_outputs/` including `best_model/`, `metrics/`, `plots/`, and `experiments/`).

> **Important Dataset Note:**  
> `all_comments_with-and-without-triplets.csv` (at the project root) is the **original dataset** containing all comments both with and without triplets. Due to performance reasons, only comments containing triplets were retained in `model_training_metrics_plots_best_model/full_comments.csv` for training and evaluation.

---

## Training on Google Colab (Recommended)

Training is recommended on **Google Colab** using the **free T4 GPU tier**.

You only need to upload the **`model_training_metrics_plots_best_model/`** folder to your Google Drive, then:

1. Open `aste.ipynb` in Google Colab and connect to a **T4 GPU** runtime.
2. Mount Google Drive, navigate to `model_training_metrics_plots_best_model/`, and install `requirements.txt`.
3. Split `full_comments.csv` into train/validation/test sets (`!python -m src.evaluation.run_eda`).
4. Start training (`!python -m src.training.train_aste ...`).

---

## Overriding Default Parameters via CLI

If no CLI arguments are provided, training uses the defaults in `model_training_metrics_plots_best_model/config.yaml`. You can override them directly from the command line using dedicated flags or arbitrary dotted keys with `--set`:

```bash
python -m src.training.train_aste \
  --output-root /content/aste_outputs \
  --max-span-width 4 \
  --pruning-ratio 0.3 \
  --with-mlm \
  --set model.width_embedding_dim=32 \
  --set model.dropout=0.1 \
  --set training.imbalance.use_class_weights=true
```

---

## What MLM Does (`--with-mlm`)

When `--with-mlm` is enabled, the pipeline runs an optional **domain-adaptive Masked Language Modeling (MLM)** pretraining stage before ASTE fine-tuning:

- It uses `comment_text` from the **training split only** (`data/splits/train.csv`) to prevent data leakage from validation or test sets.
- It applies dynamic token masking so DziriBERT adapts to Algerian Darija automotive vocabulary and phrasing.
- The adapted encoder checkpoint is saved and then passed into the standard ASTE training pipeline (where full fine-tuning continues normally).

---

## Inference

> **Note on Model Weights:**  
> This GitHub repository does not include the trained model weights (`model_weights.pt`) due to GitHub's file size limit. The weights are available on **Google Drive** (place `model_weights.pt` inside `model_training_metrics_plots_best_model/aste_outputs/best_model/` before running local inference).

After training completes:

- **Quick inference in Colab:** run the test cell at the end of `aste.ipynb` directly against the trained model.
- **Local inference:** zip and download `aste_outputs` from Colab, extract it, and run `inference.py` (or call `python -m src.inference.predict --model-dir aste_outputs/best_model --text "<comment>"` from inside `model_training_metrics_plots_best_model/`).
