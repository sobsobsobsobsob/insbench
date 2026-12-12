"""Tests of the public API: the exported names, the optional dependencies, the usage example."""

import subprocess
import sys
import textwrap

import pandas as pd
import pytest

import insbench
import insbench.baselines

PUBLIC = {
    "make_task",
    "list_levels",
    "Task",
    "Dataset",
    "Report",
    "Ceilings",
    "Card",
    "__version__",
}
OPTIONAL = ("statsmodels", "patsy", "lightgbm", "sklearn")


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-W", "error", "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_insbench_exports_exactly_the_public_api():
    assert set(insbench.__all__) == PUBLIC
    assert len(insbench.__all__) == len(PUBLIC)
    namespace: dict[str, object] = {}
    exec("from insbench import *", namespace)
    assert set(namespace) - {"__builtins__"} == PUBLIC
    assert insbench.__version__ == "0.1.0.dev0"


def test_public_objects_are_what_they_claim():
    from insbench.card import Card
    from insbench.ceilings import Ceilings
    from insbench.config import list_levels
    from insbench.metrics import Report
    from insbench.task import Dataset, Task, make_task

    assert insbench.make_task is make_task
    assert insbench.list_levels is list_levels
    assert insbench.Task is Task
    assert insbench.Dataset is Dataset
    assert insbench.Report is Report
    assert insbench.Card is Card
    assert insbench.Ceilings is Ceilings
    levels = insbench.list_levels()
    assert isinstance(levels, pd.DataFrame)
    assert levels["level"].tolist() == [0, 1, 2, 3, 4]


def test_public_objects_have_docstrings_with_examples():
    for name in PUBLIC - {"__version__"}:
        doc = getattr(insbench, name).__doc__
        assert doc, name
        assert "Examples" in doc, name


def test_baselines_exports():
    assert {"Oracle", "coefficient_recovery", "CoefficientRecovery"} <= set(
        insbench.baselines.__all__
    )
    for name in insbench.baselines.__all__:
        assert hasattr(insbench.baselines, name), name


def test_core_import_does_not_load_optional_packages():
    result = _run(
        f"""
        import sys
        import insbench, insbench.baselines
        loaded = sorted(name for name in {OPTIONAL!r} if name in sys.modules)
        print(",".join(loaded))
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_baselines_work_without_optional_packages():
    # None in sys.modules makes every import of these packages fail
    result = _run(
        f"""
        import sys
        for name in {OPTIONAL!r}:
            sys.modules[name] = None
        from insbench import make_task
        from insbench.baselines import Null, Oracle, PoissonGLM, coefficient_recovery
        task = make_task(0, n_policies=500)
        train, test = task.split()
        assert task.evaluate(Oracle(task).predict(test), on=test).score == 1.0
        task.evaluate(Null().fit(train).predict(test), on=test)
        for make in (PoissonGLM, lambda: coefficient_recovery(task)):
            try:
                make()
            except ImportError as error:
                assert "insbench[baselines]" in str(error), error
            else:
                raise AssertionError("no ImportError")
        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_usage_example_from_the_overview_runs_as_written(capsys):
    pytest.importorskip("statsmodels")
    from insbench import make_task
    from insbench.baselines import PoissonGLM

    task = make_task(
        level=2, n_policies=200_000, dgp_seed=7, seed=42, overrides={"n_noise_features": 20}
    )
    train, test = task.split()
    model = PoissonGLM().fit(train)
    print(task.evaluate(model.predict(test), on=test))

    text = capsys.readouterr().out
    assert text.startswith("insbench report: 40,000 policies")
    assert "score" in text
    assert "oracle_gini" in text
