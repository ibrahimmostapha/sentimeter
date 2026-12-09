
# Sentimeter — Sentiment Analysis in Production

Sentimeter classifies movie reviews as positive or negative
and returns a confidence score.

The model uses CountVectorizer, TF-IDF and Logistic Regression.

## Architecture

- Frontend: React and Vite
- Backend: Node.js and Express
- Inference service: Python and FastAPI
- Containerization: Docker
- Image registry: Docker Hub
- Cloud hosting: Render
- Dataset versioning: DVC and Azure Blob Storage
- Model registry: MLflow and DagsHub
- Automation: GitHub Actions

## Production

Live URL: <FILL_AFTER_DEPLOYMENT>

Model name: sentimeter-model

Production alias: champion

The application resolves the champion alias to a concrete
model version at startup and during authorized refreshes.

## Sample Inputs

1. Positive:
   "An absolute masterpiece with amazing acting."

2. Negative:
   "Terrible movie with a boring and predictable plot."

3. Mixed:
   "Slow at first, but the ending was wonderful."

4. Invalid:
   An empty sentence should return HTTP 400.

## Branch Strategy

feature/* -> dev -> staging -> main

Changes are integrated through reviewed pull requests.
Required CI checks must pass before merging.

## GitHub Actions Workflows

| Workflow | Trigger | Purpose |
|---|---|---|
| pr-ci.yml | Pull request | Lint, tests, Docker build and smoke test |
| staging.yml | Push to staging | Release candidate validation |
| deploy-prod.yml | Push to main or manual | Docker Hub and Render deployment |
| ct.yml | Manual | Dataset validation, training and promotion |
| rollback.yml | Manual | Restore an approved model version |

## Dataset Versions

- data-v1: 10,000 training reviews
- data-v2: Approximately 39,500 training reviews
- Both use the same fixed 10,000 evaluation reviews.

## Team Responsibilities

- Person 1: DevOps, Docker, CI/CD and cloud deployment.
- Person 2: Data, model training, MLflow, CT and rollback.
- Person 3: Frontend, backend, inference service and tests.

## Additional Documentation

- DEPLOYMENT.md
- ml/README_data.md
- ml/README_experiments.md
