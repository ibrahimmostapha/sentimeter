"""Repeatable rollback script: switch @champion to a previously approved version and verify live."""
import argparse
import os
import time

import requests
from mlflow.tracking import MlflowClient


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target-version", required=True, help="Previously approved MLflow version number")
    p.add_argument("--model-name", default="sentimeter-model")
    args = p.parse_args()
    client = MlflowClient()
    mv = client.get_model_version(args.model_name, str(args.target_version))
    print(f"Verified target model version exists: {args.model_name} v{mv.version} (run_id={mv.run_id})")
    client.set_registered_model_alias(args.model_name, "champion", str(args.target_version))
    print(f"Switched @champion alias on {args.model_name} -> v{args.target_version}")
    prod_url = os.getenv("PROD_URL", "").rstrip("/")
    refresh_token = os.getenv("REFRESH_TOKEN", "")
    if args.model_name == "sentimeter-model" and prod_url and refresh_token:
        r = requests.post(f"{prod_url}/api/refresh", headers={"x-refresh-token": refresh_token}, timeout=60)
        r.raise_for_status()
        for _ in range(20):
            if requests.get(f"{prod_url}/api/ready", timeout=10).status_code == 200:
                break
            time.sleep(3)
        pred = requests.post(
            f"{prod_url}/api/predict",
            json={"text": "A wonderful classic movie that I loved watching again."},
            timeout=15,
        )
        pred.raise_for_status()
        body = pred.json()
        print("Live rollback verification prediction:", body)
        assert str(body["model_version"]) == str(args.target_version)
        print(f"ROLLBACK VERIFIED: Live service restored to v{args.target_version}!")
if __name__ == "__main__":
    main()