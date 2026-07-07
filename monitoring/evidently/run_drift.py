"""CLI wrapper for the data-drift check.

The logic lives in the installed package (``fraud_detection.monitoring.drift``)
so Airflow's PythonOperator can import it directly. This wrapper keeps the
familiar ``python monitoring/evidently/run_drift.py`` entrypoint working.
"""

from fraud_detection.monitoring.drift import main

if __name__ == "__main__":
    main()
