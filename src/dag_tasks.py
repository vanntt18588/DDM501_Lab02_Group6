import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from src.config import load_config
from src.ingest import ingest as run_ingest
from src.preprocess import preprocess as run_preprocess
from src.train import train as run_train
from src.evaluate import evaluate as run_evaluate
from src.register import register as run_register


def _setup():
    cfg = load_config()
    pdir = cfg["data"]["processed_dir"]
    os.makedirs(pdir, exist_ok=True)
    return cfg, pdir


def ingest():
    cfg, _ = _setup()
    run_ingest(cfg["data"]["raw_path"])


def preprocess():
    cfg, pdir = _setup()
    df = pd.read_csv(cfg["data"]["raw_path"])
    split = run_preprocess(df, cfg["data"]["test_size"], cfg["data"]["random_state"])
    joblib.dump(split, os.path.join(pdir, "split.joblib"))


def train():
    cfg, pdir = _setup()
    X_tr, _, y_tr, _ = joblib.load(os.path.join(pdir, "split.joblib"))
    run_id, _ = run_train(X_tr, y_tr, cfg)
    return run_id                                 


def evaluate(ti):
    cfg, pdir = _setup()
    run_id = ti.xcom_pull(task_ids="train")        
    _, X_te, _, y_te = joblib.load(os.path.join(pdir, "split.joblib"))
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    pipe = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    run_evaluate(pipe, X_te, y_te, run_id, cfg["mlflow"]["tracking_uri"])


def register(ti):
    cfg, _ = _setup()
    run_id = ti.xcom_pull(task_ids="train")
    run_register(run_id, cfg["mlflow"]["registered_model"], cfg["mlflow"]["tracking_uri"])