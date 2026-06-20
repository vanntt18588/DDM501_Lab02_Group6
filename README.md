# Lab 02

The lab is to build a small pipeline on the Iris dataset, tracks experiments with MLflow, saves the
best model in the MLflow registry, and runs the pipeline with Airflow.

## Layout
```
.env                   settings for project
docker-compose.yml     mlflow + airflow + app
Dockerfile             the 'app' image
Dockerfile.airflow     the Airflow image
src/                   the five steps + Airflow wrappers
  config, ingest, preprocess, train, evaluate, register
  dag_tasks.py         
run_pipeline.py        run the pipeline once (use --register to promote)
experiments.py         run three models so MLflow has runs to compare
dags/training_dag.py   the Airflow DAG
api/main.py            FastAPI service that loads the Production model
```

## 1. Start the container
```bash
mkdir -p data mlflow
chmod -R 777 data mlflow                  

docker compose up -d --build mlflow airflow
docker compose logs airflow | grep -i password   # to get Airflow admin password

# MLflow:  http://localhost:5000
# Airflow: http://localhost:8080
```

## 2. Run the pipeline and compare models
```bash
docker compose run --rm app python run_pipeline.py
docker compose run --rm app python experiments.py

# open http://localhost:5000 and Compare the runs
```

## 3. Save the best model and serve it
```bash
# register the best run (copy its run_id from the MLflow UI)
docker compose run --rm app python run_pipeline.py --register

docker compose up -d app
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

## 4. Run it with Airflow
Open http://localhost:8080, switch on `iris_training_pipeline`, press Trigger,
and watch the five steps run in order. To retrain later, just trigger it again.

## Configuration
the configurations are in `.env` (dataset, split, model type and parameters,
MLflow target).
 Docker Compose loads it into the containers; `src/config.py`
reads the values from the environment.
 Change experiments by editing `.env`.
