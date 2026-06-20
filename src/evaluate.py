"""Stage 5 - evaluate: score the model and log metrics to the same run."""
import mlflow
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def evaluate(pipe, X_te, y_te, run_id: str, tracking_uri: str) -> dict:
    preds = pipe.predict(X_te)
    probs = pipe.predict_proba(X_te)[:, 1] if hasattr(pipe, "predict_proba") else preds
    
    metrics = {
        "accuracy": float(accuracy_score(y_te, preds)),
        "f1": float(f1_score(y_te, preds)),
        "roc_auc": float(roc_auc_score(y_te, probs))
    }
    mlflow.set_tracking_uri(tracking_uri)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)
    print(f"[evaluate] {metrics}")
    return metrics
