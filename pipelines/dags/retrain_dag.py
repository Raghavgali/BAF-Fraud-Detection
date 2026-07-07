"""Airflow DAG: retrain -> eval gate -> promote @champion.

Two ways this fires:
  * on a slow calendar cadence (quarterly baseline refresh), and
  * on demand, triggered by `fraud_drift_check` when data drift crosses threshold.

The gate and the @champion promotion already live *inside* `train_and_log`
(train.py): it registers every run but only moves the alias if the candidate
clears the recall/FPR gate. So this DAG does not re-implement the gate — it runs
the pipeline and then verifies, from the registry, whether this run's model was
the one promoted, surfacing that as the task outcome.

TaskFlow API: `@task` is the PythonOperator under the hood; the run id returned
by `retrain` flows to `report_outcome` over XCom. Heavy imports live inside the
tasks so the scheduler parses this file cheaply on every heartbeat.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.decorators import dag, task

MODEL_NAME = "fraud_xgb"

default_args = {
    "owner": "Raghav Gali",
    "depends_on_past": False,
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 1,  # retraining is expensive; don't hammer it
    "retry_delay": timedelta(hours=1),
}


@dag(
    dag_id="fraud_retrain",
    default_args=default_args,
    description="Retrain the fraud model; promote @champion only if the gate passes",
    start_date=datetime(2026, 1, 1),
    # Quarterly baseline refresh (1st of Jan/Apr/Jul/Oct). Drift-triggered runs
    # arrive out-of-band via TriggerDagRunOperator in fraud_drift_check.
    schedule="0 0 1 */3 *",
    catchup=False,
    max_active_runs=1,  # never let two retrains race the registry alias
    tags=["fraud", "training", "retrain"],
)
def fraud_retrain():
    @task
    def retrain() -> str:
        """Run the full training pipeline; return the MLflow run id.

        `train_and_log` fits the SMOTE+XGBoost recipe, logs a signed model,
        registers it, and sets @champion iff it clears the gate. It needs
        MLFLOW_TRACKING_URI (registry) and read access to TRAIN_DATA_PATH inside
        the worker — both provided by the Airflow service env in Phase 5.
        """
        from fraud_detection.train import train_and_log

        return train_and_log()

    @task
    def report_outcome(run_id: str) -> dict:
        """Verify against the registry whether *this* run became @champion.

        The promotion decision happened inside `train_and_log`; here we read the
        registry back so the DAG run itself records what shipped (promoted vs.
        registered-but-gated-out), rather than trusting a side effect silently.
        """
        from loguru import logger
        from mlflow import MlflowClient
        from mlflow.exceptions import RestException

        client = MlflowClient()
        try:
            champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
        except RestException:
            # No @champion at all: first run that failed the gate, so nothing
            # has ever been promoted. Report it plainly instead of erroring.
            logger.warning("Retrain did NOT promote and there is no @champion yet")
            return {
                "run_id": run_id,
                "champion_version": None,
                "promoted_this_run": False,
            }

        promoted = champion.run_id == run_id
        outcome = {
            "run_id": run_id,
            "champion_version": champion.version,
            "promoted_this_run": promoted,
        }
        if promoted:
            logger.success("Retrain promoted: v{} is now @champion", champion.version)
        else:
            logger.warning(
                "Retrain did NOT promote (gate held); @champion stays at v{}",
                champion.version,
            )
        return outcome

    report_outcome(retrain())


fraud_retrain()
