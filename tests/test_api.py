"""Tests of the public API: the exported names, the optional dependencies, the usage example."""

import inspect
import re
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

import insbench
import insbench.baselines

PUBLIC = {
    "Calibration",
    "Card",
    "Ceilings",
    "Dataset",
    "Report",
    "ReproducibilityWarning",
    "Task",
    "WorldError",
    "__version__",
    "evaluate",
    "evaluate_pure_premium",
    "evaluate_severity",
    "list_levels",
    "make_task",
    "postcode_table",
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
    # The shape of spec §14.11.1, not a literal, so that a version bump needs no test change.
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.dev\d+)?", insbench.__version__)


def test_public_objects_are_what_they_claim():
    from insbench._numpy import ReproducibilityWarning
    from insbench.card import Card
    from insbench.ceilings import Ceilings
    from insbench.components import WorldError
    from insbench.config import list_levels
    from insbench.geography import postcode_table
    from insbench.metrics import (
        Calibration,
        Report,
        evaluate,
        evaluate_pure_premium,
        evaluate_severity,
    )
    from insbench.task import Dataset, Task, make_task

    assert insbench.make_task is make_task
    assert insbench.list_levels is list_levels
    assert insbench.Task is Task
    assert insbench.Dataset is Dataset
    assert insbench.Report is Report
    assert insbench.Calibration is Calibration
    assert insbench.Card is Card
    assert insbench.Ceilings is Ceilings
    assert insbench.postcode_table is postcode_table
    assert insbench.evaluate is evaluate
    assert insbench.evaluate_severity is evaluate_severity
    assert insbench.evaluate_pure_premium is evaluate_pure_premium
    assert insbench.ReproducibilityWarning is ReproducibilityWarning
    assert issubclass(ReproducibilityWarning, UserWarning)
    assert insbench.WorldError is WorldError
    assert issubclass(WorldError, RuntimeError)
    assert WorldError.__module__ == "insbench.components._numerics"  # spec §14.10.1
    levels = insbench.list_levels()
    assert isinstance(levels, pd.DataFrame)
    assert levels["level"].tolist() == [0, 1, 2, 3, 4]


def test_public_objects_have_docstrings_with_examples():
    for name in PUBLIC - {"__version__"}:
        doc = getattr(insbench, name).__doc__
        assert doc, name
        assert "Examples" in doc, name


# --- the predictions are positional only; the top-level scorers (spec §14.10.1) -------------


@pytest.mark.parametrize(
    ("function", "prediction"),
    [
        (insbench.Task.evaluate, "pred_rate"),
        (insbench.Task.evaluate_severity, "pred_severity"),
        (insbench.Task.evaluate_pure_premium, "pred_premium"),
        (insbench.evaluate, "pred_rate"),
        (insbench.evaluate_severity, "pred_severity"),
        (insbench.evaluate_pure_premium, "pred_premium"),
    ],
)
def test_the_prediction_is_positional_only(function, prediction):
    parameters = inspect.signature(function).parameters
    assert parameters[prediction].kind is inspect.Parameter.POSITIONAL_ONLY
    rest = [p for name, p in parameters.items() if name not in {"self", prediction}]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in rest)
    defaults = {p.name: p.default for p in rest if p.default is not inspect.Parameter.empty}
    assert defaults == ({"power": 1.5} if prediction == "pred_premium" else {})


def test_a_prediction_by_keyword_is_refused():
    task = insbench.make_task(0, n_policies=200, dgp_seed=0, seed=0)
    _, test = task.split()
    truth = task.truth(test)
    with pytest.raises(TypeError, match="pred_rate"):
        task.evaluate(pred_rate=truth["lambda_true"], on=test)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="pred_rate"):
        insbench.evaluate(  # type: ignore[call-arg]
            pred_rate=truth["lambda_true"],
            lambda_true=truth["lambda_true"],
            exposure=test.exposure,
            claim_count=test.claim_count,
        )
    with pytest.raises(TypeError):
        insbench.evaluate(truth["lambda_true"], truth["lambda_true"])  # type: ignore[misc]


@pytest.mark.parametrize("level", [0, 2, 4])
def test_top_level_scorers_equal_the_task_methods(level):
    # Spec §14.10.1: on the clean test part, the task-free scorers equal the methods of the task
    # (as Report), for the three targets; the caller aligns the rows by policy_id.
    task = insbench.make_task(level, n_policies=3_000, dgp_seed=0, seed=0)
    _, test = task.split()
    clean = task.clean_data(test)
    assert (clean == test) is (level < 4)
    truth = task.truth(clean)
    assert truth["policy_id"].tolist() == clean.policy_id.tolist()
    rng = np.random.default_rng(0)
    noise = np.exp(rng.normal(0.0, 0.3, size=len(clean)))
    lambda_true = truth["lambda_true"].to_numpy()
    mu_true = truth["mu_true"].to_numpy()
    pp_true = truth["pp_true"].to_numpy()
    assert clean.claims is not None
    assert clean.claim_count is not None
    position = pd.Series(np.arange(len(clean)), index=clean.policy_id)
    claim_policy = position.loc[clean.claims["policy_id"]].to_numpy()
    claim_amount = clean.claims["amount"].to_numpy()
    total_amount = np.bincount(claim_policy, weights=claim_amount, minlength=len(clean))

    frequency = insbench.evaluate(
        lambda_true * noise,
        lambda_true=truth["lambda_true"],  # a Series: its index is ignored
        exposure=clean.exposure,
        claim_count=clean.claim_count,
    )
    assert isinstance(frequency, insbench.Report)
    assert frequency == task.evaluate(lambda_true * noise, on=clean)
    severity = insbench.evaluate_severity(
        mu_true * noise,
        mu_true=mu_true,
        lambda_true=lambda_true,
        exposure=clean.exposure,
        claim_count=clean.claim_count,
        claim_policy=claim_policy,
        claim_amount=claim_amount,
    )
    assert severity == task.evaluate_severity(mu_true * noise, on=clean)
    for power in (1.5, 1.2):
        premium = insbench.evaluate_pure_premium(
            pp_true * noise,
            pp_true=pp_true,
            exposure=clean.exposure,
            claim_count=clean.claim_count,
            total_amount=total_amount,
            power=power,
        )
        assert premium == task.evaluate_pure_premium(pp_true * noise, on=clean, power=power)
    assert frequency.target == "frequency"
    assert severity.target == "severity"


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
    assert insbench.card.SCHEMA_VERSION == 4  # spec §14.10.6
    assert insbench.card.MIN_READABLE_SCHEMA == 4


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
