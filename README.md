# End-to-End ML Pipeline with MLOps

Production-grade machine learning pipeline covering data preparation, feature engineering, model training with hyperparameter tuning, experiment tracking, and REST API deployment.

## Tech Stack

Python, Scikit-learn, XGBoost, MLflow, DVC, FastAPI, Docker, GitHub Actions

## Project Structure

```
ml-pipeline-mlops/
├── data/
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
├── api/
│   └── main.py
├── models/
├── tests/
│   └── test_api.py
├── .github/workflows/
│   └── ci-cd.yml
├── Dockerfile
├── dvc.yaml
├── params.yaml
├── requirements.txt
└── README.md
```

## Dataset

`data/breast_cancer.csv` — Breast Cancer Wisconsin diagnostic dataset (569 samples, 30 numeric features, binary `target` column: malignant/benign). Source: scikit-learn's built-in `load_breast_cancer` dataset, exported to CSV so the pipeline runs against a fixed file rather than fetching it at runtime.

## Setup

```bash
pip install -r requirements.txt
```

## Run Pipeline

```bash
dvc repro
```

## Run API Locally

```bash
uvicorn api.main:app --reload
```

## Run with Docker

```bash
docker build -t ml-pipeline-mlops .
docker run -p 8000:8000 ml-pipeline-mlops
```

## Run Tests

```bash
pytest tests/
```

## MLflow Tracking

```bash
mlflow ui
```
