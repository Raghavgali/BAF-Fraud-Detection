"""Airflow DAG: Evidently data-drift check -> trigger retrain on drift.

Decision tree (leading signal): run the drift check against the frozen
reference snapshot, branch on the result, and trigger the retrain DAG only when
the drifted-column share crosses the threshold. The eval gate inside the retrain
DAG is the *lagging* signal that decides whether the retrained candidate ships.

Written with the TaskFlow API: `@task` / `@task.branch` are the PythonOperator /
BranchPythonOperator under the hood, and return values flow over XCom. The one
classic operator is `TriggerDagRunOperator`, which has no decorator form; it mixes
into the decorated flow via `>>`.

Kept import-light on purpose: the heavy imports (evidently, pandas via
`fraud_detection.monitoring.drift`) live *inside* the task functions so the
scheduler can parse this file cheaply on every heartbeat.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.operators.empty import EmptyOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

# Must match the dag_id defined in retrain_dag.py.
RETRAIN_DAG_ID = "fraud_retrain"

default_args = {
    "owner": "Raghav Gali",
    "depends_on_past": False,
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(hours=1),
}


@dag(
    dag_id="fraud_drift_check",
    default_args=default_args,
    description="Data-drift check; triggers retrain when drift crosses threshold",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["fraud", "monitoring", "drift"],
)
def fraud_drift_check():
    @task
    def run_drift_check() -> dict:
        """Run the Evidently data-drift report; persist artifacts; return summary.

        The returned dict lands in XCom for the brancher. `emit_metrics` writes
        `latest_drift.json` (audit trail) and, when PROMETHEUS_PUSHGATEWAY_URL is
        set, pushes the drift gauge for Grafana.
        """
        from fraud_detection.monitoring.drift import emit_metrics, run_drift

        summary = run_drift()
        emit_metrics(summary)
        return summary

    @task.branch
    def decide(summary: dict) -> str:
        """Pick the next task_id from the drift outcome (classic branch semantics).

        Returning one task_id skips the other branch. `summary["triggered"]` is
        our own share-threshold decision (default 0.3), not Evidently's built-in
        >50% dataset_drift flag.
        """
        return "trigger_retrain" if summary["triggered"] else "no_drift"

    trigger_retrain = TriggerDagRunOperator(
        task_id="trigger_retrain",
        trigger_dag_id=RETRAIN_DAG_ID,
        # Signal only: the retrain DAG re-reads data/reference itself. Don't block
        # this DAG on the retrain finishing, and don't clobber a run already queued.
        wait_for_completion=False,
        reset_dag_run=False,
    )

    no_drift = EmptyOperator(task_id="no_drift")

    summary = run_drift_check()
    decide(summary) >> [trigger_retrain, no_drift]


fraud_drift_check()
