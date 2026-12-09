# Sentimeter — Dataset & DVC Provenance

- **Source:** Large Movie Review Dataset (IMDB 50k) via Hugging Face Datasets (`stanfordnlp/imdb`, Maas et al., ACL 2011).
- **License / Usage Terms:** Academic research & educational use (non-commercial, attribution to Stanford AI Lab).
- **Snapshot Obtained:** 50,000 labeled reviews (25k train + 25k test) -> **49,582 unique reviews** after removing 418 exact duplicates before splitting.
- **Split Design (Seed = 42, Stratified):**
  - `data/eval.csv`: **10,000 rows** (5,000 positive / 5,000 negative) — fixed held-out evaluation split unseen during fitting/tuning; identical across `v1` and `v2`.
  - `data-v1` (`data/train.csv`): **10,000 rows** stratified baseline batch.
  - `data-v2` (`data/train.csv`): **39,582 rows** cumulative batch (`data-v1` + 29,582 additional labeled reviews) simulating new labeled data delivery that triggers CT retraining.
- **Preprocessing Separation:** `CountVectorizer` and `TfidfTransformer` are inside the scikit-learn `Pipeline` and fitted exclusively on `train.csv`.

## Version Tracking Table

| Version | Git Tag | Git Commit SHA | `train.csv.dvc` MD5 | `eval.csv.dvc` MD5 | Change Summary |
|---|---|---|---|---|---|
| `v1` | `data-v1` | `85a8dfb33cd4712dff26416cb7ec22baacc2012d` | `bfb536d90e7bc67347207155ab3224b7` | `a2822982f2e2ac9ac87f25976d0e9b01` | Initial 10k baseline train split |
| `v2` | `data-v2` | `f73b1055d07bc2bd177aab52d0bb1ce4121b3264` | `035cf6861bd7f077046874f7df66357b` | `a2822982f2e2ac9ac87f25976d0e9b01` | +29,582 labeled reviews (39,582 total) |
