# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

CropAI: a college MLOps project (Atria Institute of Technology) that classifies PlantVillage leaf images (38 classes) with a Keras/EfficientNet model, served by a FastAPI backend with MongoDB-backed users/history, plain-HTML frontends, Docker, Kubernetes, and a GitHub Actions pipeline.

## Commands

Run from the repo root (`d:\crop-disease-mlops`, Windows; a `venv/` exists locally). Install: `pip install -r requirements.txt -r requirements-dev.txt` (dev adds pytest, httpx, mongomock, locust).

- Run API: `uvicorn api.main:app --host 0.0.0.0 --port 8000` (loads `models/crop_disease_model.h5` on startup; the frontends hardcode `http://localhost:8000`)
- Tests: `pytest` runs **only** `test_quality_audit.py` (see `pytest.ini`). Single test: `pytest test_quality_audit.py -k tc03`. It mocks MongoDB with `mongomock` but loads the real model, so the `.h5` file must be present. Results are dumped to `results.json`.
- `src/test_api.py` is NOT a pytest file. It is a script that hits a live server: start the API, then `python src/test_api.py`.
- Load test: `locust -f locustfile.py` (a copy also lives in `k8s/`)
- Train: `python src/train.py` (expects data under `data/`, writes `models/crop_disease_model.h5`, 224x224 inputs, batch 32). MLflow tracking in `mlflow/mlflow_tracking.py`; runs land in `mlruns/`.
- Docker: root `Dockerfile` (python 3.10, serves `api.main:app` on 8000). CI copies `docker/Dockerfile` to the root before building, so keep the two in sync. K8s manifests are in `k8s/` (deployment uses `crop-disease-app:latest` with `imagePullPolicy: Never`, i.e. a locally built image, for example on minikube or Docker Desktop).
- CI (`.github/workflows/ci-cd.yml`): py_compile syntax check of `api/main.py`, `src/dosage.py`, `src/database.py`; flake8; Docker build; security scan. It does not run pytest.

## Architecture

- `api/main.py` is the whole backend: startup initialises MongoDB (`api/database.py`) and loads the model and `models/class_names.json` (handles list, `{idx: name}` and `{name: idx}` formats). Endpoints: `/predict`, `/health`, `/classes`, `/stats`, `/api/users/*` (signup, login, google-signin, get/update), `/api/predictions/*` (save, history, outbreak), `/api/statistics`. Treatment recommendations (medicine/dosage/frequency per crop) are hardcoded dicts inside `/predict`. CORS is wide open.
- `api/database.py` is the one the API uses (imported via a `sys.path` insert). `src/database.py` is a **different** copy and has diverged. Check which one you are editing.
- `api/security.py` (scrypt password hashing, signed tokens, Google ID-token check, `.env` loading) is stdlib-only, but as of writing `api/main.py` does not import it. Do not assume auth is enforced. `main_backup.py` and `_backup_original/` are old copies, so ignore them.
- Config comes from env vars or a git-ignored `.env` (see `.env.example`): `MONGODB_URI`, `MONGODB_DATABASE`, `CROPAI_SECRET_KEY`, `GOOGLE_CLIENT_ID`. In k8s use a Secret (`k8s/secret.example.yaml`).
- `frontend/*.html` (login, index, dashboard, pricing) are large standalone single-file pages with inline JS that call the API directly. `monitoring/dashboard.html` is a custom monitoring page that fetches `localhost:8000/metrics`, but `api/main.py` does not currently define `/metrics`.
- `src/` holds ML-side scripts (`preprocess.py`, `train.py`, `predict.py`, `performance.py`, `dosage.py`, `utils.py`). `notebooks/eda.py` is the EDA script.
- `models/*.h5`, `.env` and `venv` are git-ignored, so the model file will be absent in a fresh clone (tests and the API need it).
