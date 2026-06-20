# experiments.py -- try a few models
from src.config import load_config
from src.ingest import ingest
from src.preprocess import preprocess
from src.train import train
from src.evaluate import evaluate

MODELS = [
    {'type': 'logistic_regression', 'params': {'C': 1.0}},
    {'type': 'random_forest', 'params': {'n_estimators': 100, 'max_depth': 5}},
    {'type': 'random_forest', 'params': {'n_estimators': 200, 'max_depth': 10}},
]

if __name__ == "__main__":
    cfg = load_config()
    df = ingest(cfg['data']['raw_path'])
    X_tr, X_te, y_tr, y_te = preprocess(df, cfg['data']['test_size'], cfg['data']['random_state'])
    for m in MODELS:
        cfg['model'] = m
        run_id, pipe = train(X_tr, y_tr, cfg)
        evaluate(pipe, X_te, y_te, run_id, cfg['mlflow']['tracking_uri'])
