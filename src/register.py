"""Stage 5 - register: save a run's model and mark it as Production."""
import mlflow
from mlflow.tracking import MlflowClient


def register(run_id: str, model_name: str, tracking_uri: str) -> int:
    client = MlflowClient(tracking_uri=tracking_uri)
    mv = mlflow.register_model(f"runs:/{run_id}/model", model_name)
    client.transition_model_version_stage(
        name=model_name, version=mv.version, stage="Production",
        archive_existing_versions=True,
    )
    print(f"[register] {model_name} v{mv.version} -> Production")
    return mv.version
