
# Sentimeter — Deployment Guide

## Deployment Architecture

GitHub Actions builds the production Docker image,
pushes it to Docker Hub and triggers Render to deploy
the exact published image digest.

The container runs Express and FastAPI simultaneously.
Express serves the built React frontend.

FastAPI loads the approved MLflow champion model at runtime.

## Deployment Triggers

- Pull requests: CI tests and container smoke tests.
- Push to staging: Release candidate validation.
- Push to main: Automated production deployment.
- Manual CT workflow: Model training and promotion.
- Manual rollback workflow: Restore an approved model.

## Local Deployment

Build the image:

    docker build -t sentimeter:local .

Run the container using locally configured environment
variables:

    docker run -p 3000:3000 --env-file .env sentimeter:local

The .env file must never be committed to Git.

Required runtime variables:

- PORT
- INFERENCE_URL
- MLFLOW_TRACKING_URI
- MLFLOW_TRACKING_USERNAME
- MLFLOW_TRACKING_PASSWORD
- MODEL_NAME
- MODEL_ALIAS
- REFRESH_TOKEN

## Health and Readiness

GET /api/health checks whether the service is running.

GET /api/ready returns HTTP 200 only when an approved
model is loaded and ready for inference.

GET /api/model-info returns the loaded model version.

Render uses /api/ready as the production health check.

## Failure and Rollback

If the model cannot be loaded at startup, the service
must not report readiness.

If model refresh fails, the application should retain
the previously loaded healthy model.

To roll back a model, execute rollback.yml with the
desired approved target version.

The workflow updates the champion alias, refreshes the
application and verifies the loaded model version.

Application rollback is separate from model rollback.
A previous Docker image can be redeployed through Render.

## Twelve-Factor App Implementation

### 1. Codebase

One shared GitHub repository with feature, dev,
staging and main branches.

### 2. Dependencies

Dependencies are declared in Python requirements files
and Node.js package-lock.json files.

Docker isolates the runtime environment.

### 3. Config

Configuration and credentials are provided through
environment variables and GitHub Actions secrets.

No credentials are stored in Git or Docker images.

### 4. Backing Services

DagsHub MLflow and Azure Blob Storage are external
services accessed through configuration.

### 5. Build, Release, Run

GitHub Actions builds the image, Docker Hub stores it,
and Render runs the image with runtime configuration.

### 6. Processes

The application runs as stateless server processes.
No persistent user session or training data is stored
inside the production container.

### 7. Port Binding

Express listens on 0.0.0.0 using the PORT variable.

FastAPI listens internally on 127.0.0.1:8000.

### 8. Concurrency

The application uses separate Express and FastAPI
processes. Its stateless design permits future scaling,
subject to hosting plan limitations.

### 9. Disposability

The start.sh script handles termination signals and
stops both server processes during shutdown.

### 10. Dev/Prod Parity

Local testing, CI, staging and production use the
same Dockerfile and model-loading architecture.

### 11. Logs

Express and Uvicorn write logs to stdout and stderr.
Render collects production container logs.

### 12. Admin Processes

Dataset validation, model training, promotion and
rollback execute as standalone scripts in GitHub Actions.

## Hosting Limitations

The Render free service may spin down during inactivity.
The next request can experience a cold-start delay.

Memory usage, model-loading time and deployment readiness
must be verified during integration.
