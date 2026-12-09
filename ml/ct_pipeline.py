"""Continuous Training (CT) orchestrator: Validate -> Evaluate Champion -> Train -> Gate -> Promote & Verify."""
import argparse
import os
import time

import mlflow
import mlflow.sklearn
import pandas as pd
import requests
from mlflow.tracking import MlflowClient

from ml.promotion import (
    MIN_IMPROVEMENT,
    PRIMARY_METRIC,
    QUALITY_FLOOR,
    evaluate_promotion,
    should_retrain,
)
from ml.train import evaluate_model, train_and_log
from ml.validate_data import validate_dataset


def refresh_and_verify_live_app(expected_version: str) -> None:
    prod_url = os.getenv("PROD_URL", "").rstrip("/")
    refresh_token = os.getenv("REFRESH_TOKEN", "")
    if not prod_url or not refresh_token:
        print("PROD_URL or REFRESH_TOKEN not set; skipping live refresh (expected during initial v1 pre-deploy).")
        return
    print(f"Triggering live model refresh at {prod_url}/api/refresh ...")
    resp = requests.post(f"{prod_url}/api/refresh", headers={"x-refresh-token": refresh_token}, timeout=60)
    resp.raise_for_status()
    print("Refresh response:", resp.json())
    for _ in range(20):
        r = requests.get(f"{prod_url}/api/ready", timeout=10)
        if r.status_code == 200:
            break
        time.sleep(3)
    else:
        raise RuntimeError("Live app failed to report /api/ready after model refresh!")
    pred = requests.post(
        f"{prod_url}/api/predict",
        json={"text": "An extraordinary film with brilliant acting and an inspiring story!"},
        timeout=15,
    )
    pred.raise_for_status()
    body = pred.json()
    print("Live verification prediction:", body)
    assert str(body["model_version"]) == str(expected_version), (
        f"Expected live version {expected_version}, got {body['model_version']}"
    )
    print(f"VERIFIED: Live production app is serving champion v{expected_version}!")
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-version", required=True)
    p.add_argument("--model-name", default="sentimeter-model")
    p.add_argument("--quality-floor", type=float, default=QUALITY_FLOOR)
    p.add_argument("--min-improvement", type=float, default=MIN_IMPROVEMENT)
    p.add_argument("--max-features", type=int, default=None)
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--skip-refresh", action="store_true")
    args = p.parse_args()
    # Step 1: Validate dataset contract & train/eval separation
    print("=== Step 1: Validating DVC dataset ===")
    summary = validate_dataset("data/train.csv", "data/eval.csv")
    print("Validation passed:", summary)
    client = MlflowClient()
    eval_df = pd.read_csv("data/eval.csv")
    # Step 2: Evaluate current champion on identical held-out eval split & decide whether to retrain
    print("=== Step 2: Evaluating current champion ===")
    champion_version = None
    champion_score = None
    champion_dataset = None
    try:
        mv = client.get_model_version_by_alias(args.model_name, "champion")
        champion_version = str(mv.version)
        champion_model = mlflow.sklearn.load_model(f"models:/{args.model_name}/{champion_version}")
        champ_metrics, _, _ = evaluate_model(champion_model, eval_df)
        champion_score = champ_metrics[PRIMARY_METRIC]
        run_data = client.get_run(mv.run_id).data
        champion_dataset = run_data.tags.get("dataset_version") or run_data.params.get("dataset_version")
        print(f"Current champion: v{champion_version} (dataset={champion_dataset}, {PRIMARY_METRIC}={champion_score:.4f})")
    except Exception as exc:  # noqa: BLE001
        print(f"No existing champion for {args.model_name} ({exc}).")
    retrain, retrain_reason = should_retrain(
        champion_score, champion_dataset, args.dataset_version, args.quality_floor
        )
    if args.force_retrain:
        retrain, retrain_reason = True, "Forced retraining via workflow_dispatch input."
    print(f"Retraining decision: {retrain} — {retrain_reason}")
    if not retrain:
        return
    # Step 3: Train candidate & compare against champion on the SAME held-out eval split
    print("=== Step 3: Training candidate model ===")
    run_id, cand_metrics = train_and_log(
        "data/train.csv", "data/eval.csv", args.dataset_version,
        max_features=args.max_features, run_name=f"ct-{args.model_name}-{args.dataset_version}",
    )
    candidate_score = cand_metrics[PRIMARY_METRIC]
    promoted, promo_reason = evaluate_promotion(
        candidate_score, champion_score, args.quality_floor, args.min_improvement
    )
    print(f"Promotion decision: {promoted} — {promo_reason}")
    # Log CT decision & registry versions back onto the MLflow run
    client.set_tag(run_id, "ct_retrain_reason", retrain_reason)
    client.set_tag(run_id, "ct_decision", "promoted" if promoted else "retained")
    client.set_tag(run_id, "ct_promotion_reason", promo_reason)
    client.set_tag(run_id, "previous_champion_version", str(champion_version or "none"))
    # Step 4: Register & promote if passing; retain previous champion if failing
    if promoted:
        reg = mlflow.register_model(f"runs:/{run_id}/model", args.model_name)
        new_version = str(reg.version)
        client.set_registered_model_alias(args.model_name, "champion", new_version)
        client.set_tag(run_id, "new_champion_version", new_version)
        print(f"Moved @champion alias on {args.model_name} -> v{new_version}")
        if args.model_name == "sentimeter-model" and not args.skip_refresh:
            refresh_and_verify_live_app(new_version)
    else:
        client.set_tag(run_id, "new_champion_version", str(champion_version or "none"))
        print(f"Retained existing @champion (v{champion_version}). Reason: {promo_reason}")
if __name__ == "__main__":
    main()
