"""Airflow DAG: the Iris training pipeline, five steps in order.

ingest -> preprocess -> train -> evaluate -> register
"""
import sys
from datetime import datetime

sys.path.insert(0, "/opt/airflow")

from airflow import DAG
from airflow.operators.python import PythonOperator

from src import dag_tasks as T

with DAG(
    dag_id="churn_training_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule="@weekly",
    catchup=False,
    tags=["ddm501", "lab02"],
) as dag:

    ingest = PythonOperator(task_id="ingest", python_callable=T.ingest)
    preprocess = PythonOperator(task_id="preprocess", python_callable=T.preprocess)
    train = PythonOperator(task_id="train", python_callable=T.train)
    evaluate = PythonOperator(task_id="evaluate", python_callable=T.evaluate)
    register = PythonOperator(task_id="register", python_callable=T.register)

    ingest >> preprocess >> train >> evaluate >> register
