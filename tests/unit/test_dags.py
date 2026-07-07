"""Static checks on the Airflow DAG files.

Airflow is not a test/CI dependency (it only runs inside the orchestration
container), so these parse the DAG modules with `ast` instead of importing them.
The point is to guard the cross-DAG trigger contract: `fraud_drift_check`
triggers `fraud_retrain`, and that id must match the retrain DAG's `dag_id`, or
the trigger silently points at nothing.
"""

from __future__ import annotations

import ast
from pathlib import Path

_DAGS = Path(__file__).resolve().parents[2] / "pipelines" / "dags"
_DRIFT = _DAGS / "drift_dag.py"
_RETRAIN = _DAGS / "retrain_dag.py"


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def _dag_id(tree: ast.Module) -> str:
    """Pull the dag_id keyword from the @dag(...) decorator."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            if isinstance(dec, ast.Call) and getattr(dec.func, "id", None) == "dag":
                for kw in dec.keywords:
                    if kw.arg == "dag_id" and isinstance(kw.value, ast.Constant):
                        return kw.value.value
    raise AssertionError("no @dag(dag_id=...) found")


def _module_constant(tree: ast.Module, name: str) -> str:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            assert isinstance(node.value, ast.Constant)
            return node.value.value
    raise AssertionError(f"module constant {name} not found")


def _trigger_target_name(tree: ast.Module) -> str:
    """Return the Name passed to TriggerDagRunOperator(trigger_dag_id=...)."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "TriggerDagRunOperator"
        ):
            for kw in node.keywords:
                if kw.arg == "trigger_dag_id" and isinstance(kw.value, ast.Name):
                    return kw.value.id
    raise AssertionError("no TriggerDagRunOperator(trigger_dag_id=<Name>) found")


def test_dag_files_parse():
    _tree(_DRIFT)
    _tree(_RETRAIN)


def test_drift_triggers_the_retrain_dag_id():
    drift_tree = _tree(_DRIFT)
    retrain_dag_id = _dag_id(_tree(_RETRAIN))
    # The drift DAG's RETRAIN_DAG_ID constant must equal the retrain DAG's id...
    assert _module_constant(drift_tree, "RETRAIN_DAG_ID") == retrain_dag_id
    # ...and the trigger operator must actually reference that constant.
    assert _trigger_target_name(drift_tree) == "RETRAIN_DAG_ID"


def test_expected_dag_ids():
    assert _dag_id(_tree(_DRIFT)) == "fraud_drift_check"
    assert _dag_id(_tree(_RETRAIN)) == "fraud_retrain"
