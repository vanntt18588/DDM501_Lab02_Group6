"""Run the pipeline.

    docker compose run --rm app python run_pipeline.py
    docker compose run --rm app python run_pipeline.py --register
"""
import argparse

from src.config import load_config
from src.ingest import ingest
from src.preprocess import preprocess
from src.train import train
from src.evaluate import evaluate
from src.register import register


def main(do_register: bool = False):
    cfg = load_config()
    df = ingest(cfg["data"]["raw_path"])
    X_tr, X_te, y_tr, y_te = preprocess(
        df, cfg["data"]["test_size"], cfg["data"]["random_state"]
    )
    run_id, pipe = train(X_tr, y_tr, cfg)
    print(evaluate(pipe, X_te, y_te, run_id, cfg["mlflow"]["tracking_uri"]))
    if do_register:
        register(run_id, cfg["mlflow"]["registered_model"], cfg["mlflow"]["tracking_uri"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", dest="do_register", action="store_true")
    main(**vars(ap.parse_args()))
