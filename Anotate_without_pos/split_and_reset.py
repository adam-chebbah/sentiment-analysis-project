"""
split_and_reset.py
------------------
1. Reads annotated_comments.csv
2. Saves rows that HAVE annotations → annotated_results.csv
3. Identifies comments that are FULLY unannotated (every row for that comment_id has no aspect)
4. Writes those comments back to comments.xlsx so the notebook can re-run on them
"""

import pandas as pd
import os

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
ANNOTATED_CSV = os.path.join(BASE_DIR, "annotated_comments.csv")
RESULTS_CSV   = os.path.join(BASE_DIR, "annotated_results.csv")
INPUT_XLSX    = os.path.join(BASE_DIR, "comments.xlsx")
REMAINING_CSV = os.path.join(BASE_DIR, "remaining_comments.csv")   # optional log

# ── 1. Load the current annotated CSV ────────────────────────────────────────
df = pd.read_csv(ANNOTATED_CSV)

print(f"Total rows in annotated_comments.csv : {len(df)}")

# A row is annotated when the 'aspect' column is non-empty
annotated_mask = df["aspect"].notna() & (df["aspect"].astype(str).str.strip() != "")

annotated_df   = df[annotated_mask].copy()
unannotated_df = df[~annotated_mask].copy()

print(f"  → annotated rows   : {len(annotated_df)}")
print(f"  → unannotated rows : {len(unannotated_df)}")

# ── 2. Save annotated rows to a new CSV ──────────────────────────────────────
annotated_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")
print(f"\n[OK] Annotated rows saved to: {RESULTS_CSV}")

# ── 3. Find comment_ids that are FULLY unannotated ───────────────────────────
#   A comment is "done" if at least one of its rows has a real triplet.
annotated_ids   = set(annotated_df["comment_id"].unique())
unannotated_ids = set(unannotated_df["comment_id"].unique())
truly_unannotated_ids = unannotated_ids - annotated_ids

print(f"\nUnique comment_ids that got some annotation : {len(annotated_ids)}")
print(f"Unique comment_ids with NO annotation at all: {len(truly_unannotated_ids)}")

# ── 4. Rebuild comments.xlsx from the original, keeping only unannotated ones ─
original_df = pd.read_excel(INPUT_XLSX)

# Find the comment column (same logic as the notebook)
comment_col = next(
    (c for c in original_df.columns if "comment" in c.lower()), None
)
if comment_col is None:
    comment_col = original_df.columns[0]

# The original Excel rows are 0-indexed; comment_id in the CSV is 1-indexed
# Map: comment_id (1-based) → original row index (0-based)
remaining_df = original_df[
    original_df.index.isin([cid - 1 for cid in truly_unannotated_ids])
].copy()

remaining_df.to_excel(INPUT_XLSX, index=False)
print(f"\n[OK] comments.xlsx overwritten with {len(remaining_df)} unannotated comments.")

# Optional: save a plain CSV log of what's remaining
remaining_df[[comment_col]].to_csv(REMAINING_CSV, index=False, encoding="utf-8-sig")
print(f"[OK] Remaining comments also saved to: {REMAINING_CSV}")

# ── 5. Overwrite annotated_comments.csv with just the unannotated rows ────────
#   This resets the output so the notebook starts clean for the remaining batch.
header_df = pd.DataFrame(columns=["comment_id", "comment", "aspect", "opinion", "sentiment"])
header_df.to_csv(ANNOTATED_CSV, index=False, encoding="utf-8-sig")
print(f"\n[OK] annotated_comments.csv reset (header only) – ready for next run.")
print("\nDone! You can now re-run the notebook.")
