"""Download IMDB 50k, deduplicate, and create fixed eval (10k) + v1 (10k) or v2 (~39.5k) train split."""
import argparse
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
EVAL_SIZE = 10_000
V1_TRAIN_SIZE = 10_000
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2"], required=True)
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()
    print("Loading stanfordnlp/imdb from Hugging Face Datasets...")
    ds = load_dataset("stanfordnlp/imdb")
    rows = []
    for split_name in ("train", "test"):
        for item in ds[split_name]:
            rows.append({
                "review": str(item["text"]).strip(),
                "sentiment": "positive" if int(item["label"]) == 1 else "negative",
            })
    df = pd.DataFrame(rows)
    before = len(df)
    df = df.drop_duplicates(subset=["review"]).reset_index(drop=True)
    print(f"Loaded {before} rows -> {len(df)} unique reviews after deduplication.")
    # Fixed held-out evaluation split (10,000 rows) — IDENTICAL across v1 and v2
    train_pool, eval_df = train_test_split(
        df, test_size=EVAL_SIZE, random_state=SEED, stratify=df["sentiment"]
    )
    train_pool = train_pool.reset_index(drop=True)
    eval_df = eval_df.reset_index(drop=True)
    if args.version == "v1":
        train_df, _ = train_test_split(
            train_pool, train_size=V1_TRAIN_SIZE, random_state=SEED, stratify=train_pool["sentiment"]
        )
        train_df = train_df.reset_index(drop=True)
    else:
        # v2 is cumulative: contains all v1 rows + remaining ~29.5k labeled reviews
        train_df = train_pool
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    eval_df.to_csv(out_dir / "eval.csv", index=False)
    print(f"[{args.version}] Saved train.csv ({len(train_df)} rows) & eval.csv ({len(eval_df)} rows).")
if __name__ == "__main__":
    main()