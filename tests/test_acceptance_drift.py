"""The drift criterion of the v0.3 acceptance protocol (docs/spec.md §12.12, D-107), run as written.

With drift switched on, every baseline scores lower out of time than at random:
Score(out_of_time) < Score(random) for every model of each target, at every
level 0-3 and in every world ``dgp_seed`` 2000-2019 (``seed = dgp_seed``), with
no exception; the `Oracle` scores exactly 1 on both splits, as a check of the
protocol. Each (level, world, setting) is generated once, as
``make_task(level, n_policies=200_000, dgp_seed=d, seed=d, overrides=...)`` with
the overrides of the setting applied to the level preset, and split twice,
``split("random", 0.2)`` and ``split("out_of_time", 0.2)``; the models of the
setting's target are fitted on the training part of each split and scored on
its test part.

The settings (F for the frequency models, S for the severity, P for the pure
premium) and the models of each target come from ``benchmarks/drift_table.py``
(`SETTINGS`, `TARGET_SETTING`, `MODELS_BY_TARGET`, with its `models_for`,
`build_model` and `evaluator`), the single source of the values that the
tuning rule of §12.12 chose (D-107, D-125: r_S = 0.10, r_P = 0.15; κ = -0.12 is
``insbench.timeline.LEVEL_TREND``, read by the world when it is built). The
script is loaded by its file path when the first test runs, not at collection;
its import sets the thread variables of OpenMP and BLAS to 1 for its own
workers, and the loader restores the environment afterwards.

Every warning of a fit is recorded, not raised (``filterwarnings = error`` is
in force). The D-045 warnings (training levels without claims, an estimate that
may not exist) are expected for the models with flat one-hot blocks of the hc
columns at level 3 (`PoissonGLM` and `PoissonGAM`, spec §12.10), as in the
level-3 table of ``tests/test_acceptance.py``; every other warning fails
`test_drift_fits_warn_only_about_levels_without_claims`. An exception in a fit,
a prediction or an evaluation is recorded with its message and its Scores are
NaN, so the criterion fails on it ("no exception") and the table still prints.
On failure a test prints the table of its level: per (world, setting) and
model, both Scores, the margin and the seconds, then the warnings and errors.

The criterion tests are marked ``drift``, ``slow`` and ``v03_acceptance``
(`ACCEPTANCE_MARKS`) and are skipped unless ``--runslow``, ``--rundrift`` and
``--runv03`` are all given (D-107): they take from about 27 minutes to an hour
in one process and peak at about 5 GB (4.9 GB measured on tuning worlds), set
by `PoissonGAM`'s dense statsmodels fit at levels 0-2 on 160,000 training
policies, and the settings they read must be fixed and
recorded before any acceptance run (spec §12.12). The check of the settings'
structure, `test_drift_settings_follow_the_spec`, generates no world and runs
in the fast suite. The nightly CI runs the criterion in its own job
(``python -m pytest --runslow --rundrift -m drift``, plus ``--runv03`` once the
settings are recorded);
``benchmarks/drift_table.py run ... --first 2000 --last 2019 --workers 3`` runs
the same protocol in parallel for the stage report.

The worlds 2000-2019 are pre-registered (D-090): nothing in this module may be
adjusted to the results it shows.

Cost, measured on a laptop (10 cores, default BLAS threads) on the tuning
worlds ``dgp_seed`` 0 and 1 (``seed = dgp_seed``) with the settings before the tuning,
per world: about 14 s at level 0, 14 s at level 1, 24 s at level 2 and 28 s at
level 3 on an idle machine (the frequency setting F takes two thirds, with
`PoissonGAM` its largest part), and 24-67 s per level under heavy load: 27 min
to about 1 h for 20 worlds and 4 levels. The peak resident set size was 4.9 GB
at level 2 (`PoissonGAM`), 2.3-2.8 GB at the other levels.
"""

import functools
import gc
import importlib.util
import os
import re
import sys
import time
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import numpy as np
import pandas as pd
import pytest

import insbench.baselines
from insbench import make_task

# --- protocol (docs/spec.md §12.12) ----------------------------------------------------

DRIFT_TABLE_PATH: Final = Path(__file__).resolve().parents[1] / "benchmarks" / "drift_table.py"
"""The benchmark script that holds the drift settings and the models of each target."""
N_POLICIES: Final = 200_000
"""§12.12 Data: policies per task; the sample seed of a world is its ``dgp_seed``."""
TEST_SIZE: Final = 0.2
"""§12.12 Data: share of policies in the test part of both splits."""
SPLIT_KINDS: Final = ("random", "out_of_time")
"""§12.12 Data: the two splits; the margin is the Score on the first minus that on the second."""
DRIFT_LEVELS: Final = (0, 1, 2, 3)
"""§12.12 Drift, scope: every level 0-3 at its preset plus the drift setting."""
ACCEPTANCE_WORLDS_V03: Final = tuple(range(2000, 2020))
"""§12.12 Worlds (D-090): the 20 fresh, pre-registered worlds of the v0.3 criteria."""
HC_COLUMNS: Final = ("vehicle_model", "postcode")
"""The high-cardinality columns of ``X`` (at level 3)."""
FLAT_HC_MODELS: Final = frozenset({"PoissonGLM", "PoissonGAM"})
"""Models with flat one-hot blocks of the hc columns (spec §12.10), which meet levels
without training claims at level 3 and then warn as D-045 says."""
D045_WARNING: Final = re.compile(r"have no claims|may not exist")
"""The two D-045 warnings of a Poisson fit (as in ``tests/test_acceptance.py``)."""
TABLE_COLUMNS: Final = ("random", "out_of_time", "margin", "seconds")
"""Numeric columns of the drift table, in the order they are printed."""
ACCEPTANCE_MARKS: Final = (pytest.mark.slow, pytest.mark.drift, pytest.mark.v03_acceptance)
"""Marks of every test on the worlds 2000-2019: it needs ``--runslow --rundrift --runv03``."""
ACCEPTANCE_LEVELS: Final = [
    pytest.param(level, marks=ACCEPTANCE_MARKS, id=str(level)) for level in DRIFT_LEVELS
]
"""`DRIFT_LEVELS` as parameters of the criterion tests, with `ACCEPTANCE_MARKS`."""


# --- the drift settings and models -----------------------------------------------------


@functools.cache
def _drift_table() -> ModuleType:
    """Load ``benchmarks/drift_table.py`` by its path, leaving ``os.environ`` as it was."""
    environment = dict(os.environ)
    spec = importlib.util.spec_from_file_location("_insbench_drift_table", DRIFT_TABLE_PATH)
    assert spec is not None, DRIFT_TABLE_PATH
    assert spec.loader is not None, DRIFT_TABLE_PATH
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # so that its dataclasses and pickling find it
    try:
        spec.loader.exec_module(module)
    finally:
        os.environ.clear()
        os.environ.update(environment)
    return module


# --- one level, world and setting ------------------------------------------------------


def _run(
    compute: Any, name: str, expected: bool, log: list[tuple[str, bool, str]]
) -> tuple[float, float]:
    """Return the Score of ``compute()`` (NaN on an exception) and its seconds.

    Warnings are recorded in `log` as ``(name, is_expected, text)``, an
    exception as ``(name, False, "error: ...")``. A warning is expected if
    `expected` is true and it is a D-045 ``RuntimeWarning``.
    """
    start = time.perf_counter()
    score = float("nan")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            score = float(compute())
        except Exception as error:  # recorded; the criterion fails on the NaN Score
            log.append((name, False, f"error: {type(error).__name__}: {error}"))
    for record in caught:
        message = str(record.message)
        is_expected = (
            expected
            and issubclass(record.category, RuntimeWarning)
            and D045_WARNING.search(message) is not None
        )
        log.append((name, is_expected, f"{record.category.__name__}: {message}"))
    gc.collect()  # fitted statsmodels objects hold reference cycles
    return score, time.perf_counter() - start


def _score(task: Any, target: str, name: str, train: Any, test: Any, evaluate: Any) -> float:
    """Fit model `name` of `target` (or the `Oracle`) on `train` and score it on `test`."""
    if name == "Oracle":
        model = insbench.baselines.Oracle(task, target=target)
    else:
        model = _drift_table().build_model(name, target)
    prediction = model.fit(train).predict(test)
    del model
    return float(evaluate(prediction, on=test).score)


@functools.cache
def _setting_rows(level: int, dgp_seed: int, setting: str) -> tuple[dict[str, Any], ...]:
    """Run the §12.12 drift protocol for one level, world and setting.

    Returns one row per model of the setting's target (`models_for`) and one
    for the `Oracle`, with the Scores of both splits, the ``margin``
    Score(random) - Score(out_of_time), the ``seconds`` of the fits,
    predictions and evaluations on both splits and the ``warnings`` as
    ``(split, expected, text)``.
    """
    drift_table = _drift_table()
    (target,) = [name for name, own in drift_table.TARGET_SETTING.items() if own == setting]
    names = ("Oracle", *drift_table.models_for(target, level))
    task = make_task(
        level,
        n_policies=N_POLICIES,
        dgp_seed=dgp_seed,
        seed=dgp_seed,
        overrides=dict(drift_table.SETTINGS[setting]),
    )
    flat_hc = any(column in task.data.X.columns for column in HC_COLUMNS)
    evaluate = drift_table.evaluator(task, target)
    rows = {
        name: {
            "level": level,
            "dgp_seed": dgp_seed,
            "setting": setting,
            "target": target,
            "model": name,
            "seconds": 0.0,
            "warnings": [],
        }
        for name in names
    }
    for kind in SPLIT_KINDS:
        train, test = task.split(kind, test_size=TEST_SIZE)
        for name in names:
            row = rows[name]
            compute = functools.partial(_score, task, target, name, train, test, evaluate)
            log: list[tuple[str, bool, str]] = []
            row[kind], seconds = _run(compute, kind, flat_hc and name in FLAT_HC_MODELS, log)
            row["seconds"] += seconds
            row["warnings"].extend(log)
        del train, test
        gc.collect()
    for row in rows.values():
        row["margin"] = row["random"] - row["out_of_time"]
        row["warnings"] = tuple(row["warnings"])
    del task
    gc.collect()
    return tuple(rows.values())


@functools.cache
def _level_table(level: int) -> pd.DataFrame:
    """Return the drift table of `level`: one row per world, setting and model (and Oracle)."""
    settings = tuple(_drift_table().TARGET_SETTING.values())
    rows = [
        row
        for dgp_seed in ACCEPTANCE_WORLDS_V03
        for setting in settings
        for row in _setting_rows(level, dgp_seed, setting)
    ]
    return pd.DataFrame(rows).set_index(["dgp_seed", "setting", "model"])


def _report(level: int) -> str:
    """Format the drift table of `level`, its warnings and errors, for a failure."""
    drift_table = _drift_table()
    table = _level_table(level)
    numbers = table[list(TABLE_COLUMNS)]
    lines = [
        f"level {level}: {N_POLICIES:,} policies, seed = dgp_seed, splits {SPLIT_KINDS} "
        f"{TEST_SIZE}; settings {drift_table.SETTINGS} (kappa "
        f"{drift_table.library_level_trend()}); Scores on the test parts, "
        "margin = random - out_of_time",
        numbers.to_string(float_format=lambda value: f"{value:.6g}"),
        "smallest margin per setting and model (Oracle excluded):",
    ]
    models = table.drop(index="Oracle", level="model")
    smallest = models["margin"].groupby(level=["setting", "model"]).min()
    lines += [f"  {setting} {model}: {value:.6g}" for (setting, model), value in smallest.items()]
    lines.append("warnings and errors (expected: D-045 warnings of flat hc models at level 3):")
    for (dgp_seed, setting, model), log in table["warnings"].items():
        for kind, is_expected, text in log:
            label = "expected" if is_expected else "UNEXPECTED"
            lines.append(f"  {dgp_seed} {setting} {model} {kind} ({label}): {text}")
    return "\n" + "\n".join(lines)


# --- the criterion ---------------------------------------------------------------------


@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_drift_every_model_scores_lower_out_of_time(level: int) -> None:
    # Spec §12.12, Drift: Score(out_of_time) < Score(random) for every model, level and world,
    # with no exception (an exception leaves NaN Scores, which fail here).
    table = _level_table(level).drop(index="Oracle", level="model")
    failing = table.index[~(table["out_of_time"] < table["random"])].tolist()
    assert not failing, (
        f"level {level}: Score(out_of_time) >= Score(random) or no Score for "
        f"(dgp_seed, setting, model) {failing}" + _report(level)
    )


@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_drift_oracle_scores_one_on_both_splits(level: int) -> None:
    # Spec §12.12, Check.
    table = _level_table(level).xs("Oracle", level="model")
    scores = table[list(SPLIT_KINDS)].to_numpy()
    assert np.all(scores == 1.0), f"level {level}: the Oracle must score exactly 1" + _report(level)


@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_drift_fits_warn_only_about_levels_without_claims(level: int) -> None:
    # Spec §12.12, Implementation: warnings are recorded, as filterwarnings = error is in
    # force; only the D-045 warnings of the flat hc models at level 3 are expected.
    table = _level_table(level)
    failing = [
        index
        for index, log in table["warnings"].items()
        if any(not is_expected for _, is_expected, _ in log)
    ]
    assert not failing, f"level {level}: unexpected warnings or errors in {failing}" + _report(
        level
    )


def test_drift_settings_follow_the_spec() -> None:
    # Spec §12.12, Settings and Models: the single source in benchmarks/drift_table.py must
    # have the structure of the spec, whatever values the tuning rule fills in (D-107). It
    # generates no world, so it runs in the fast suite.
    drift_table = _drift_table()
    settings, kappa = drift_table.SETTINGS, drift_table.library_level_trend()
    assert drift_table.TARGET_SETTING == {"frequency": "F", "severity": "S", "pure_premium": "P"}
    assert settings["F"] == {"covariate_drift": 1.0, "concept_drift": 1.0, "inflation": 0.0}
    assert kappa != 0.0
    assert settings["S"]["covariate_drift"] == 1.0
    assert settings["S"]["concept_drift"] == 0.0
    assert settings["S"]["inflation"] > 0.0
    assert settings["P"]["covariate_drift"] == 1.0
    assert settings["P"]["inflation"] > 0.0
    # The frequency trend and the inflation must not cancel for the pure premium.
    assert settings["P"]["concept_drift"] == 0.0 or (
        settings["P"]["concept_drift"] == 1.0 and kappa > 0.0
    )
    assert drift_table.models_for("frequency", 0) == (
        "Null",
        "PoissonGLM",
        "PoissonGAM",
        "LightGBMPoisson",
    )
    assert drift_table.models_for("frequency", 3) == (
        *drift_table.models_for("frequency", 0),
        "PoissonGLMM",
    )
    for level in DRIFT_LEVELS:
        assert drift_table.models_for("severity", level) == ("Null", "GammaGLM")
        assert drift_table.models_for("pure_premium", level) == ("Null", "LightGBMTweedie")
