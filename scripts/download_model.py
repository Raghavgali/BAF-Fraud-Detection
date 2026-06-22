import os
import mlflow
import shutil

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))

model_uri = "models:/XGBoost_Prod@production"

downloaded_path = mlflow.artifacts.download_artifacts(model_uri)
shutil.copytree(downloaded_path, "xgb_model_local")

