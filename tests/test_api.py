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
    "postcode_table",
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
    assert insbench.__version__ == "0.3.0.dev0"


def test_public_objects_are_what_they_claim():
    from insbench.card import Card
    from insbench.ceilings import Ceilings
    from insbench.config import list_levels
    from insbench.geography import postcode_table
    from insbench.metrics import Report
    from insbench.task import Dataset, Task, make_task

    assert insbench.make_task is make_task
    assert insbench.list_levels is list_levels
    assert insbench.Task is Task
    assert insbench.Dataset is Dataset
    assert insbench.Report is Report
    assert insbench.Card is Card
    assert insbench.Ceilings is Ceilings
    assert insbench.postcode_table is postcode_table
    levels = insbench.list_levels()
    assert isinstance(levels, pd.DataFrame)
    assert levels["level"].tolist() == [0, 1, 2, 3, 4]


def test_public_objects_have_docstrings_with_examples():
    for name in PUBLIC - {"__version__"}:
        doc = getattr(insbench, name).__doc__
        assert doc, name
        assert "Examples" in doc, name


@pytest.mark.parametrize(
    "method",
    [
        "split",
        "evaluate",
        "evaluate_severity",
        "evaluate_pure_premium",
        "truth",
        "clean_data",
        "ceilings",
        "card",
    ],
)
def test_task_methods_have_docstrings_with_examples(method):
    doc = getattr(insbench.Task, method).__doc__
    assert doc, method
    for section in ("Returns", "Examples"):
        assert section in doc, (method, section)


def test_card_linear_coefficients_stay_properties():
    # v0.1 API: Card.linear_coefficients is a property (frequency); v0.2 adds the severity one.
    assert isinstance(insbench.Card.linear_coefficients, property)
    assert isinstance(insbench.Card.severity_linear_coefficients, property)
    assert insbench.card.SCHEMA_VERSION == 4  # spec §13.11


def test_severity_workflow_of_the_public_api():
    # Spec §10.5-10.7 through the public names only: claims, truth, the three targets.
    task = insbench.make_task(1, n_policies=4_000, dgp_seed=7, seed=42)
    train, test = task.split()
    assert list(train.claims.columns) == ["policy_id", "claim_id", "amount", "claim_date"]
    truth = task.truth(test)
    assert list(truth.columns) == ["policy_id", "lambda_true", "mu_true", "pp_true"]
    rate = train.claim_count.sum() / train.exposure.sum()
    severity = train.claims["amount"].sum() / train.claim_count.sum()
    frequency_report = task.evaluate([rate] * len(test), on=test)
    severity_report = task.evaluate_severity([severity] * len(test), on=test)
    premium_report = task.evaluate_pure_premium([rate * severity] * len(test), on=test)
    reports = (frequency_report, severity_report, premium_report)
    assert [report.target for report in reports] == ["frequency", "severity", "pure_premium"]
    assert [report.power for report in reports] == [1.0, 2.0, 1.5]
    assert all(report.score <= 0.0 for report in reports)  # constants: at best 0
    assert "severity" in str(severity_report)
    card = task.card()
    assert card.calibration["targets"]["severity"] == task.knobs["target_sev"]
    assert len(card.severity_linear_coefficients) == 39


def test_level_3_workflow_of_the_public_api():
    # Spec §12.3, §12.11 through the public names only: the hc columns and their geometry.
    task = insbench.make_task(3, n_policies=2_000, dgp_seed=7, seed=42)
    features = task.data.X
    assert list(features.columns[10:12]) == ["vehicle_model", "postcode"]
    table = insbench.postcode_table(len(features["postcode"].cat.categories))
    assert list(table["postcode"]) == list(features["postcode"].cat.categories)
    card = task.card()
    assert card.knobs["n_postcodes"] == len(table) == 2_000
    shares = card.world["reference"]["shares"]
    assert list(shares) == ["linear", "nonlinear", "vehicle_model", "postcode", "interaction"]


def test_level_4_workflow_of_the_public_api():
    # Spec §13.8, §13.10 through the public names only: observed records, clean data, the
    # evaluation against the clean truth.
    task = insbench.make_task(4, n_policies=2_000, dgp_seed=7, seed=42)
    data = task.data
    assert len(data) > task.n_policies == 2_000  # copy records
    assert data.X.isna().any().any()
    clean = task.clean_data(data)
    assert len(clean) == task.n_policies
    assert not clean.X.isna().any().any()
    train, test = task.split()
    truth = task.truth(test)
    assert task.evaluate(truth["lambda_true"], on=test).score == 1.0
    assert task.evaluate_severity(truth["mu_true"], on=test).score == 1.0
    assert task.evaluate_pure_premium(truth["pp_true"], on=test).score == 1.0
    rate = train.claim_count.sum() / train.exposure.sum()
    report = task.evaluate([rate] * len(test), on=test)
    assert report == task.evaluate([rate] * len(test), on=task.clean_data(test))
    assert report.score <= 0.0
    assert insbench.list_levels().loc[4, "available"]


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
        truth = task.truth(test)
        assert task.evaluate_severity(truth["mu_true"], on=test).score == 1.0
        assert task.evaluate_pure_premium(truth["pp_true"], on=test).score == 1.0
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
