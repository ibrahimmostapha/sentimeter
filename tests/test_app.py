
import mlflow
import mlflow.sklearn
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfTransformer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ml_service import app as app_module


def train_and_register(model_name, set_champion=True):
    X = [
        "amazing masterpiece loved every minute wonderful acting",
        "brilliant story fantastic film inspiring cinematography",
        "great movie heartwarming performance highly recommend",
        "terrible boring movie complete waste of time awful",
        "horrible acting worst script dull predictable disaster",
        "bad direction unwatchable mess regretted watching",
    ]

    y = [
        "positive",
        "positive",
        "positive",
        "negative",
        "negative",
        "negative",
    ]

    model = make_pipeline(
        CountVectorizer(),
        TfidfTransformer(),
        LogisticRegression(max_iter=700),
    )

    model.fit(X, y)

    experiment = mlflow.set_experiment("sentimeter-test-experiment")

    with mlflow.start_run(experiment_id=experiment.experiment_id):
        info = mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=model_name,
        )

    version = str(info.registered_model_version)

    if set_champion:
        MlflowClient().set_registered_model_alias(
            model_name, "champion", version
        )

    return version


@pytest.fixture
def test_registry(tmp_path, monkeypatch):
    uri = (tmp_path / "mlruns").as_uri()
    previous_uri = mlflow.get_tracking_uri()

    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MODEL_NAME", "sentimeter-test")
    monkeypatch.setenv("MODEL_ALIAS", "champion")

    monkeypatch.setattr(
        app_module, "state", app_module.ModelState()
    )

    mlflow.set_tracking_uri(uri)

    yield uri

    mlflow.set_tracking_uri(previous_uri)


# TEST 1: Successful predictions and response format
def test_predictions_and_output_schema(test_registry):
    v1 = train_and_register("sentimeter-test")

    samples = [
        ("Amazing brilliant masterpiece!", "positive"),
        ("   Terrible boring awful waste of time!   ", "negative"),
        ("Great film! " * 80, "positive"),
    ]

    with TestClient(app_module.app) as client:
        assert client.get("/ready").status_code == 200

        for text, expected in samples:
            response = client.post(
                "/predict", json={"text": text}
            )

            assert response.status_code == 200

            body = response.json()

            assert body["sentiment"] == expected
            assert 0.0 <= body["confidence"] <= 1.0
            assert body["model_name"] == "sentimeter-test"
            assert body["model_alias"] == "champion"
            assert body["model_version"] == v1


# TEST 2: Invalid inputs
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": ""},
        {"text": "   \n\t "},
        {"text": 12345},
        {"text": "a" * 10_001},
        {"text": None},
        {"text": ["great movie"]},
    ],
)
def test_invalid_inputs(test_registry, payload):
    with TestClient(app_module.app) as client:
        response = client.post("/predict", json=payload)

        assert response.status_code == 422


# TEST 3: Champion selection, promotion and rollback
def test_champion_selection(test_registry):
    v1 = train_and_register(
        "sentimeter-test", set_champion=True
    )

    v2 = train_and_register(
        "sentimeter-test", set_champion=False
    )

    assert v1 == "1"
    assert v2 == "2"

    registry = MlflowClient()

    with TestClient(app_module.app) as client:
        # v2 exists but is not approved.
        info = client.get("/model-info").json()

        assert info["model_version"] == v1

        # Promote v2.
        registry.set_registered_model_alias(
            "sentimeter-test", "champion", v2
        )

        # The running service still uses v1.
        assert (
            client.get("/model-info").json()["model_version"]
            == v1
        )

        # Refresh the running service.
        response = client.post("/refresh")

        assert response.status_code == 200
        assert response.json()["model_version"] == v2

        prediction = client.post(
            "/predict", json={"text": "Amazing movie"}
        )

        assert prediction.status_code == 200
        assert prediction.json()["model_version"] == v2

        # Rollback to v1.
        registry.set_registered_model_alias(
            "sentimeter-test", "champion", v1
        )

        response = client.post("/refresh")

        assert response.status_code == 200
        assert response.json()["model_version"] == v1

        prediction = client.post(
            "/predict", json={"text": "Amazing movie"}
        )

        assert prediction.status_code == 200
        assert prediction.json()["model_version"] == v1


# TEST 4: Service is not ready without a champion
def test_not_ready_without_champion(test_registry):
    with TestClient(app_module.app) as client:
        assert client.get("/ready").status_code == 503

        assert client.get("/model-info").status_code == 503

        response = client.post(
            "/predict", json={"text": "Great movie"}
        )

        assert response.status_code == 503


# TEST 5: Failed refresh preserves the working model
def test_failed_refresh_keeps_previous_model(test_registry):
    v1 = train_and_register("sentimeter-test")

    with TestClient(app_module.app) as client:
        assert client.get("/ready").status_code == 200

        MlflowClient().delete_registered_model_alias(
            "sentimeter-test", "champion"
        )

        response = client.post("/refresh")

        assert response.status_code == 503
        assert client.get("/ready").status_code == 200

        prediction = client.post(
            "/predict", json={"text": "Great movie"}
        )

        assert prediction.status_code == 200
        assert prediction.json()["model_version"] == v1
