"""Load pipeline configuration from environment variables (the .env file).

"""
import os


def load_config() -> dict:
    return {
        "data": {
            "raw_path": os.environ.get("RAW_PATH", "data/raw.csv"),
            "processed_dir": os.environ.get("PROCESSED_DIR", "data/processed"),
            "test_size": float(os.environ.get("TEST_SIZE", "0.2")),
            "random_state": int(os.environ.get("RANDOM_STATE", "42")),
        },
        "model": {
            "type": os.environ.get("MODEL_TYPE", "random_forest"),
            "params": {
                "n_estimators": int(os.environ.get("N_ESTIMATORS", "200")),
                "max_depth": int(os.environ.get("MAX_DEPTH", "5")),
            },
        },
        "mlflow": {
            "tracking_uri": os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
            "experiment": os.environ.get("MLFLOW_EXPERIMENT", "churn-pipeline"),
            "registered_model": os.environ.get("REGISTERED_MODEL", "churn-classifier"),
        },
    }
