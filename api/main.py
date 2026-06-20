"""FastAPI service loading its model from MLflow.

It serves whatever model is in the Production stage of 'churn-classifier'.
Register a model first (run_pipeline.py --register), then start this service.
"""
import os
import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI
from typing import Dict, Any

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
MODEL_URI = os.environ.get("MODEL_URI", "models:/churn-classifier/Production")

app = FastAPI(title="Churn Classifier")
model = mlflow.pyfunc.load_model(MODEL_URI)


@app.get("/")
def root():
    return {"message": "Churn Classifier API. Use /predict to get predictions."}

@app.get("/health")
def health():
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/predict")
def predict(data: Dict[str, Any]):
    # Note: data should have all the preprocessed features used by the model
    # Wait, the pipeline has standard scaler in it. But the one-hot encoding was done before the pipeline!
    # So the model expects the already one-hot encoded dataframe!
    # That means the user must pass the exact columns.
    X = pd.DataFrame([data])
    
    return {"prediction": int(model.predict(X)[0])}
