"""Train CountVectorizer -> TfidfTransformer -> LogisticRegression pipeline and log to MLflow."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.SubprocessError, OSError):
        return os.getenv("GITHUB_SHA", "unknown")
def get_dvc_md5(dvc_file: str) -> str:
    path = Path(dvc_file)
    if not path.exists():
        return "not-tracked"
    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(meta.get("outs", [{}])[0].get("md5", "unknown"))
def build_pipeline(max_iter: int = 700, c_param: float = 1.0, max_features: int | None = None):
    return make_pipeline(
        CountVectorizer(max_features=max_features),
        TfidfTransformer(),
        LogisticRegression(max_iter=max_iter, C=c_param),
    )
def evaluate_model(model, eval_df: pd.DataFrame) -> tuple[dict, str, object]:
    X_eval = eval_df["review"].astype(str)
    y_eval = eval_df["sentiment"].astype(str)
    y_pred = model.predict(X_eval)
    y_prob = model.predict_proba(X_eval)[:, list(model.classes_).index("positive")]
    metrics = {
        "f1_macro": float(f1_score(y_eval, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_eval, y_pred)),
        "precision_macro": float(precision_score(y_eval, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_eval, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score((y_eval == "positive").astype(int), y_prob)),
    }
    report = classification_report(y_eval, y_pred, digits=4)
    return metrics, report, (y_eval, y_pred)

def train_and_log(
    train_path: str,
    eval_path: str,
    dataset_version: str,
    max_iter: int = 700,
    c_param: float = 1.0,
    max_features: int | None = None,
    experiment_name: str = "sentimeter-imdb",
    run_name: str | None = None,
) -> tuple[str, dict]:
    mlflow.set_experiment(experiment_name)
    train_df = pd.read_csv(train_path)
    eval_df = pd.read_csv(eval_path)
    model_tfidf = build_pipeline(max_iter=max_iter, c_param=c_param, max_features=max_features)
    model_tfidf.fit(train_df["review"].astype(str), train_df["sentiment"].astype(str))
    metrics, report, (y_eval, y_pred) = evaluate_model(model_tfidf, eval_df)
    with mlflow.start_run(run_name=run_name or f"train-{dataset_version}") as run:
        mlflow.set_tags({
            "git_commit_sha": get_git_sha(),
            "dataset_version": dataset_version,
            "train_dvc_md5": get_dvc_md5("data/train.csv.dvc"),
            "eval_dvc_md5": get_dvc_md5("data/eval.csv.dvc"),
        })
        mlflow.log_params({
            "vectorizer": "CountVectorizer+TfidfTransformer",
            "classifier": "LogisticRegression",
            "max_iter": max_iter,
            "C": c_param,
            "max_features": str(max_features),
            "dataset_version": dataset_version,
            "train_rows": len(train_df),
            "eval_rows": len(eval_df),
        })
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            rep_file = Path(tmp) / "classification_report.txt"
            rep_file.write_text(report, encoding="utf-8")
            mlflow.log_artifact(str(rep_file), artifact_path="evaluation")
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(y_eval, y_pred, ax=ax, cmap="Blues")
            ax.set_title(f"Sentimeter ({dataset_version}) — F1={metrics['f1_macro']:.4f}")
            cm_file = Path(tmp) / "confusion_matrix.png"
            fig.savefig(cm_file, bbox_inches="tight")
            plt.close(fig)
            mlflow.log_artifact(str(cm_file), artifact_path="evaluation")
        mlflow.sklearn.log_model(model_tfidf, artifact_path="model")
        print(f"Logged run {run.info.run_id} | metrics={metrics}")
        return run.info.run_id, metrics

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--eval", default="data/eval.csv")
    p.add_argument("--dataset-version", required=True)
    p.add_argument("--max-iter", type=int, default=700)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--max-features", type=int, default=None)
    args = p.parse_args()
    train_and_log(args.train, args.eval, args.dataset_version, args.max_iter, args.c, args.max_features)
