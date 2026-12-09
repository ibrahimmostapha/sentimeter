
import os
import threading
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

MAX_TEXT_LEN = 10_000


class ModelState:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.model_name = os.getenv("MODEL_NAME", "sentimeter-model")
        self.model_alias = os.getenv("MODEL_ALIAS", "champion")
        self.model_version = None
        self.run_id = None
        self.last_error = None

    def load_champion(self):
        model_name = os.getenv("MODEL_NAME", "sentimeter-model")
        model_alias = os.getenv("MODEL_ALIAS", "champion")
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        try:
            client = MlflowClient()

            mv = client.get_model_version_by_alias(
                model_name, model_alias
            )

            concrete_version = str(mv.version)

            loaded_model = mlflow.sklearn.load_model(
                f"models:/{model_name}/{concrete_version}"
            )

            # Verify that the model supports prediction.
            loaded_model.predict(["sanity check movie review"])
            loaded_model.predict_proba(["sanity check movie review"])

            with self.lock:
                self.model = loaded_model
                self.model_name = model_name
                self.model_alias = model_alias
                self.model_version = concrete_version
                self.run_id = str(mv.run_id)
                self.last_error = None

            return self.info()

        except Exception as exc:
            with self.lock:
                self.last_error = str(exc)
            raise

    def info(self):
        with self.lock:
            return {
                "ready": self.model is not None,
                "model_name": self.model_name,
                "model_alias": self.model_alias,
                "model_version": self.model_version,
                "run_id": self.run_id,
            }


state = ModelState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        state.load_champion()
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: Startup model load failed: {exc}")

    yield


app = FastAPI(
    title="Sentimeter ML Inference Worker",
    lifespan=lifespan
)


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_LEN
    )


@app.get("/ready")
def ready():
    info = state.info()

    if not info["ready"] or info["model_version"] is None:
        raise HTTPException(
            status_code=503,
            detail="Approved model not ready"
        )

    return {
        "status": "ready",
        "model_version": info["model_version"]
    }


@app.get("/model-info")
def model_info():
    info = state.info()

    if not info["ready"]:
        raise HTTPException(
            status_code=503,
            detail="Approved model not loaded yet"
        )

    return info


@app.post("/predict")
def predict(req: PredictRequest):
    cleaned = req.text.strip()

    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Review text cannot be empty or whitespace only."
        )

    with state.lock:
        model = state.model
        version = state.model_version
        name = state.model_name
        alias = state.model_alias

    if model is None or version is None:
        raise HTTPException(
            status_code=503,
            detail="Approved model not loaded"
        )

    pred_label = str(model.predict([cleaned])[0])
    probs = model.predict_proba([cleaned])[0]
    confidence = float(max(probs))

    return {
        "sentiment": pred_label,
        "confidence": round(confidence, 4),
        "model_name": name,
        "model_alias": alias,
        "model_version": version,
    }


@app.post("/refresh")
def refresh():
    try:
        info = state.load_champion()

        return {
            "status": "refreshed",
            **info
        }

    except Exception:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail="Failed to refresh champion model"
        )
