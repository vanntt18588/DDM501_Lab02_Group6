"""Stage 3 - train: fit a scaler+model Pipeline and log it to MLflow."""
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier


def _estimator(cfg: dict):
    name = cfg["model"]["type"]
    params = cfg["model"]["params"]
    if name == "random_forest":
        return RandomForestClassifier(**params)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, **params)
    if name == "knn":
        return KNeighborsClassifier(**params)
    raise ValueError(f"unknown model type: {name}")


def train(X_tr, y_tr, cfg: dict):
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run() as run:
        mlflow.log_param("model_type", cfg["model"]["type"])
        mlflow.log_params(cfg["model"]["params"])
        pipe = Pipeline(
            [("scaler", StandardScaler()), ("model", _estimator(cfg))]
        ).fit(X_tr, y_tr)
        mlflow.sklearn.log_model(pipe, artifact_path="model")
        print(f"[train] run_id={run.info.run_id} model={cfg['model']['type']}")
        return run.info.run_id, pipe
