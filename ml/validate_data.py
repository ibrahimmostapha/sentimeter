"""Data contract & train/eval separation validator (halts CT on any failure)."""
import argparse
import sys

import pandas as pd

REQUIRED_COLS = {"review", "sentiment"}
VALID_LABELS = {"positive", "negative"}
def validate_dataset(train_path: str, eval_path: str, min_train: int = 1000, min_eval: int = 1000) -> dict:
    train_df = pd.read_csv(train_path)
    eval_df = pd.read_csv(eval_path)
    for name, df, min_rows in (("train", train_df, min_train), ("eval", eval_df, min_eval)):
        missing = REQUIRED_COLS - set(df.columns)
        if missing:
            raise ValueError(f"[{name}] Missing required columns: {missing}")
        if len(df) < min_rows:
            raise ValueError(f"[{name}] Too few rows: {len(df)} < {min_rows}")
        if df["review"].isna().any() or df["sentiment"].isna().any():
            raise ValueError(f"[{name}] Null values detected in review or sentiment")
        if (df["review"].astype(str).str.strip() == "").any():
            raise ValueError(f"[{name}] Empty or whitespace-only reviews detected")
        bad_labels = set(df["sentiment"].unique()) - VALID_LABELS
        if bad_labels:
            raise ValueError(f"[{name}] Invalid labels detected: {bad_labels}")
        if len(df["sentiment"].unique()) < 2:
            raise ValueError(f"[{name}] Must contain both positive and negative classes")
    train_texts = set(train_df["review"].astype(str).str.strip())
    eval_texts = set(eval_df["review"].astype(str).str.strip())
    overlap = train_texts.intersection(eval_texts)
    if overlap:
        raise ValueError(f"Train/eval data leakage detected: {len(overlap)} overlapping reviews!")
    return {
        "train_rows": len(train_df),
        "eval_rows": len(eval_df),
        "train_positive_ratio": round(float((train_df["sentiment"] == "positive").mean()), 4),
        "eval_positive_ratio": round(float((eval_df["sentiment"] == "positive").mean()), 4),
    }
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--eval", default="data/eval.csv")
    args = p.parse_args()
    try:
        summary = validate_dataset(args.train, args.eval)
        print("DATA VALIDATION PASSED:", summary)
    except (ValueError, OSError) as exc:
        print(f"DATA VALIDATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)