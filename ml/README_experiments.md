# Sentimeter — Experiment Tracking & Promotion Policy

- **Shared MLflow Server:** DagsHub (`https://dagshub.com/ibrahimmostapha/sentimeter.mlflow`)
- **Model Pipeline:** `CountVectorizer -> TfidfTransformer -> LogisticRegression(max_iter=700)`
- **Primary Metric:** `f1_macro` (**higher is better**)
  - *Why it matters for Sentimeter:* Users submit both positive and negative movie reviews. Macro F1 balances precision and recall equally across both classes so a model cannot score high by favoring one sentiment.
- **Retraining Rule:** Retrain when no `champion` exists, when a new validated dataset version arrives (`data-v2 != data-v1`), or when the current champion's `f1_macro` on `eval.csv` drops below `0.80`.
- **Promotion Quality Gates (Defined Before Evaluation):**
  1. **Quality Floor:** `candidate_f1_macro >= 0.80`
  2. **Minimum Improvement:** `candidate_f1_macro >= champion_f1_macro + 0.005` (+0.5% macro F1 on the exact same 10,000-row held-out `eval.csv`)

## Logged Runs & Production Choice (Fill After Running CT in Phase 2)

| Run | Dataset | Registry Version | `f1_macro` | `accuracy` | Decision |
|---|---|---|---|---|---|
| Baseline (`v1`) | `data-v1` (10k) | `v1` | `~0.8662` | `~0.8664` | Promoted (initial `@champion`) |
| Retrain (`v2`) | `data-v2` (39.5k) | `v2` | `~0.8923` | `~0.8924` | Promoted (`+0.04 >= +0.005`, new `@champion`) |
| Controlled Reject | `data-v2` (`max_features=50`) | Not promoted | `~0.6522` | `~0.0.6523` | Retained existing `@champion` (below floor/delta) |
