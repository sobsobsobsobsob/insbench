"""Acceptance protocol of v0.4 (docs/spec.md §13.12): data defects, the clean truth, level 4.

Every test here is marked ``slow`` and ``v04_acceptance`` and is skipped unless
both ``--runslow`` and ``--runv04`` are given (the pattern of D-124, in
``tests/conftest.py``): the worlds ``dgp_seed`` 3000-3019 are pre-registered
(D-129), the level-4 preset is tuned on ``dgp_seed`` 0-99 with ``seed`` 0 and
its noise estimate uses ``dgp_seed`` 0 with ``seed`` 1-20 (§13.10), and nothing
in this module may be adjusted to the results it shows. A routine ``pytest
--runslow`` therefore never scores these worlds; ``pytest --runslow --runv04
-m v04_acceptance`` runs the protocol, once the tuned preset is recorded
(D-139, D-140). A1 (corruption off = v0.3, bit for bit) lives in the fast suite:
the golden tests, the stream spy and ``tests/test_properties.py``.

Data (§13.12): each world is ``make_task(4, n_policies=200_000, dgp_seed=d,
seed=d)``, split ``"random"`` and ``"out_of_time"`` with ``test_size`` 0.2; its
**twin** is the same call with the four defect rates at 0 (`TWIN_OVERRIDES`),
which has the identical clean truth, claims and test policies (A2). Each world
and its twin are generated once per session (`_world_row` is cached; the twin
after the task is freed, so the peak holds one of them):

* on the observed task, both splits: the `Oracle` of the three targets on both
  parts (A3), the L4.1 models (`L41_MODELS`) fitted on the training part and
  predicting the test part, and on the random split the two models without the
  hc columns of L4.2; for every observed fit the evaluation on the observed
  test part must equal that on ``task.clean_data(test)`` field by field (A3),
  and the frequency Excess must equal the §8.1 formula recomputed here from
  ``task.truth(test)`` and the clean exposure;
* L4.3: the shares of the card, the additive ceiling of the random test part
  (clean features and exposure, §13.8), the frozen-time oracle of §12.12 proxy
  (ii) on both splits (clean features and exposure, τ̄ over the distinct
  training policies), and the tail threshold of the card;
* on the twin, random split: the L4.2 models and the flat `PoissonGLM` and
  `PoissonGAM` (reported), for Score(clean).

Every warning of a fit is recorded, not raised (``filterwarnings = error`` is in
force). The D-045 warnings of the flat `PoissonGLM` and `PoissonGAM` (training
levels without claims, an estimate that may not exist) are expected, as at level
3; any other warning, a defect rule's included (D-141), fails
`test_l41_fits_warn_only_about_levels_without_claims`. An exception in a fit, a
prediction or an evaluation is recorded with its message and the Score is NaN,
so the criterion fails on it and the table still prints. A failure prints the
per-world table: the shares, the additive margin, the margin of L4.3 (c), the
Scores observed and clean and their drops, the defect counts, the failures and
the warnings.

A2 runs the seven settings of §13.12 on ``dgp_seed`` = ``seed`` = 3000 with
200,000 policies, each against its twin; the frequency check uses 1,000,000
policies of world 3000 at level 4.

Cost (estimates of §13.12, not measured on acceptance worlds): per world two
generations of about 2 s and 22 model fits (eight observed and eight clean on
the random split, six observed out of time), about 70-110 s; 25-40 min for the
20 worlds, A2 about 1-2 min, the frequency check about 5 s; peak about 3 GB
(`PoissonGLMM` and the flat GAM on 160,000 training rows). The functions of
this module take the world and the size as arguments, so they were smoke-run
on tuning worlds with few policies, never on 3000-3019.
"""

import dataclasses
import functools
import gc
import math
import re
import time
import warnings
from collections.abc import Callable
from typing import Any, Final

import numpy as np
import pandas as pd
import pytest

import insbench.baselines
import insbench.timeline
from insbench import Dataset, Task, make_task
from insbench.config import COPY_ID_OFFSET, DEFECT_KNOBS
from insbench.corruption import error_columns
from insbench.missingness import missing_blocks

pytestmark = [pytest.mark.slow, pytest.mark.v04_acceptance]

# --- protocol and thresholds (docs/spec.md §13.12) -------------------------------------

LEVEL: Final = 4
"""The level of the v0.4 criteria (``real_life``, spec §13.10)."""
N_POLICIES: Final = 200_000
"""§13.12 Data: policies per world; the sample seed of a world is its ``dgp_seed``."""
TEST_SIZE: Final = 0.2
"""§13.12 Data: share of policies in the test part (40,000 policies)."""
SPLIT_KINDS: Final = ("random", "out_of_time")
"""§13.12 Data: both splits, for L4.1, A3 and L4.3 (c); L4.2 and L4.3 (b) use the first."""
ACCEPTANCE_WORLDS_V04: Final = tuple(range(3000, 3020))
"""§13.12 Worlds (D-129, owner): the 20 fresh, pre-registered worlds, with ``seed = dgp_seed``.

Never used for tuning or probes: the level-4 preset is tuned on ``dgp_seed``
0-99 with ``seed`` 0 and its noise estimated on ``dgp_seed`` 0 with ``seed``
1-20 (§13.10); the benchmark tools refuse these worlds outside protocol mode.
"""
TWIN_OVERRIDES: Final[dict[str, object]] = dict.fromkeys(DEFECT_KNOBS, 0.0)
"""§13.12 Data: the overrides of the twin, every defect rate at 0.

``missing_mechanism`` keeps its value, which does nothing at ``missing_rate`` 0.
"""
TARGETS: Final = ("frequency", "severity", "pure_premium")
"""The three targets of the `Oracle` check (A3)."""
HC_COLUMNS: Final = ("vehicle_model", "postcode")
"""The high-cardinality columns of ``X``, dropped for the ``-nohc`` models (as in L3.2)."""
D045_WARNING: Final = re.compile(r"have no claims|may not exist")
"""The two D-045 warnings of a Poisson fit, as in ``tests/test_acceptance.py``."""
FLAT_MODELS: Final = ("PoissonGLM", "PoissonGAM")
"""The flat models with one-hot hc blocks: their D-045 warnings are expected (L4.1, §12.10).

They are also the two models fitted both ways and reported without an L4.2
criterion: near a Score of 0 their drop is noise of either sign (§13.12).
"""


@dataclasses.dataclass(frozen=True)
class _Model:
    """A model of the protocol: its target, how to build it, and whether it drops the hc columns."""

    target: str
    build: Callable[[], Any]
    drop_hc: bool = False


MODELS: Final[dict[str, _Model]] = {
    "Null": _Model("frequency", lambda: insbench.baselines.Null()),
    "severity/Null": _Model("severity", lambda: insbench.baselines.Null(target="severity")),
    "pure_premium/Null": _Model(
        "pure_premium", lambda: insbench.baselines.Null(target="pure_premium")
    ),
    "PoissonGLM": _Model("frequency", lambda: insbench.baselines.PoissonGLM()),
    "PoissonGAM": _Model("frequency", lambda: insbench.baselines.PoissonGAM()),
    "LightGBMPoisson": _Model("frequency", lambda: insbench.baselines.LightGBMPoisson()),
    "PoissonGLMM": _Model("frequency", lambda: insbench.baselines.PoissonGLMM(spatial=True)),
    "severity/GammaGLM": _Model("severity", lambda: insbench.baselines.GammaGLM()),
    "pure_premium/LightGBMTweedie": _Model(
        "pure_premium", lambda: insbench.baselines.LightGBMTweedie()
    ),
    "PoissonGLM-nohc": _Model("frequency", lambda: insbench.baselines.PoissonGLM(), True),
    "PoissonGAM-nohc": _Model("frequency", lambda: insbench.baselines.PoissonGAM(), True),
}
"""Every model of the protocol by key: ``<target>/<class>`` for severity and pure premium.

`PoissonGLMM` has ``spatial=True`` and `LightGBMTweedie` its default power 1.5
(scored by ``evaluate_pure_premium`` at its default power 1.5), as L4.2 asks.
"""
L41_MODELS: Final = (
    "Null",
    "severity/Null",
    "pure_premium/Null",
    "PoissonGLM",
    "PoissonGAM",
    "LightGBMPoisson",
    "PoissonGLMM",
    "severity/GammaGLM",
    "pure_premium/LightGBMTweedie",
)
"""§13.12 L4.1: fitted on the observed training part of both splits; `PoissonGLM` and
`PoissonGAM` flat, since ``X`` has the hc columns."""
L42_MODELS: Final = (
    "LightGBMPoisson",
    "PoissonGLMM",
    "PoissonGLM-nohc",
    "PoissonGAM-nohc",
    "severity/GammaGLM",
    "pure_premium/LightGBMTweedie",
)
"""§13.12 L4.2: the six models of the criterion, in the order of the spec."""
TWIN_MODELS: Final = (*L42_MODELS, *FLAT_MODELS)
"""Fitted on the twin's random split: the L4.2 models and the two reported flat models."""
OBSERVED_RANDOM_MODELS: Final = (*L41_MODELS, "PoissonGLM-nohc", "PoissonGAM-nohc")
"""Fitted on the observed random split: L4.1 and the two L4.2 models without the hc columns."""

L42_MIN_WORLDS: Final = 18
"""§13.12 L4.2: Score(observed) < Score(clean), strictly, in at least 18 of the 20 worlds.

The owner's wording of L3.1 and L3.2 (D-085), kept for v0.4 (D-129). The level-4
preset is confirmed only if every L4.2 drop is at least 4 sd of its noise in
each of the tuning worlds 0-19 (§13.10, tuning rule step 2), so two failures of
20 leave room for worlds where the defects happen to bite less, not for a model
that ignores them.
"""
MIN_HC_SHARE: Final = 0.08
"""§13.12 L4.3 (a): ``shares["vehicle_model"] + shares["postcode"]`` in every world.

Exact shares of Var_R(log lambda) from the card (as L3.3), with no sample
noise; the defects do not change the world, so this is L3.3 at the level-4
preset.
"""
MIN_STRUCTURE: Final = 0.08
"""§13.12 L4.3 (b): ``1 - additive ceiling`` of the random test part in every world.

The level-2 criterion of §9, on the clean features and the clean exposure
(§13.8): the ceilings read the truth, not the observed records.
"""
FREQUENCY_N_POLICIES: Final = 1_000_000
"""§13.12 Frequency sanity check: policies of the check."""
FREQUENCY_DGP_SEED: Final = 3000
"""§13.12 Frequency sanity check: the world, with ``seed = dgp_seed``."""
FREQUENCY_TOLERANCE: Final = 0.02
"""§13.12 Frequency sanity check: ``sum(N) / sum(e)`` within ±2 % of ``sum(e lambda) / sum(e)``.

The spec's argument: the relative sd of the ratio at 1,000,000 policies is about
0.45 % (Poisson, Θ and policy noise of §9), so the band is about 4.4 sd. The
comparison is with the period truth λ, not ``target_freq``: under concept drift
``target_freq`` holds at τ = 0 on R only.
"""
EXCESS_RTOL: Final = 1e-12
"""§13.12 A3: relative tolerance of the recomputed Excess.

The spec's value. The metric is accurate to about 1e-15 relative per term
(§8.1). The recomputation uses the plain log1p form, which loses relative
accuracy as mu approaches y; such terms are tiny in the sum. The largest
relative difference of the two sums on tuning worlds was 4.1e-16 (D-154).
"""

A2_DGP_SEED: Final = 3000
"""§13.12 A2: the world of the check, with ``seed = dgp_seed`` and `N_POLICIES` policies."""
A2_SETTINGS: Final[dict[str, tuple[int, dict[str, object] | None, tuple[str, ...]]]] = {
    "level 3, missing MCAR": (3, {"missing_rate": 0.1, "missing_mechanism": "MCAR"}, ("missing",)),
    "level 3, missing MAR": (3, {"missing_rate": 0.1, "missing_mechanism": "MAR"}, ("missing",)),
    "level 3, missing MNAR": (3, {"missing_rate": 0.1, "missing_mechanism": "MNAR"}, ("missing",)),
    "level 3, errors": (3, {"error_rate": 0.05}, ("errors",)),
    "level 3, duplicates": (3, {"duplicate_rate": 0.05}, ("duplicates",)),
    "level 3, exposure": (3, {"exposure_error_rate": 0.05}, ("exposure",)),
    "level 4 preset": (4, None, ("missing", "errors", "duplicates", "exposure")),
}
"""§13.12 A2: per setting ``(level, overrides, defects asserted present)``."""


# --- fits ------------------------------------------------------------------------------


def _without_hc(data: Dataset) -> Dataset:
    """Return `data` without the hc columns in ``X`` (as L3.2); the rest is unchanged."""
    dropped = [column for column in HC_COLUMNS if column in data.X.columns]
    return dataclasses.replace(data, X=data.X.drop(columns=dropped))


def _evaluator(task: Task, target: str) -> Callable[..., Any]:
    """Return the evaluation of `task` for `target`."""
    methods: dict[str, Callable[..., Any]] = {
        "frequency": task.evaluate,
        "severity": task.evaluate_severity,
        "pure_premium": task.evaluate_pure_premium,
    }
    return methods[target]


def _recomputed_excess(task: Task, prediction: np.ndarray, test: Dataset) -> float:
    r"""Return :math:`\sum 2e\,h(\lambda, \hat\lambda) / \sum e` of §8.1, from the clean truth.

    ``h(y, mu) = (mu - y) - y log1p((mu - y) / y)``: the plain log1p form, not the
    series that §8.1 uses for mu near y, so that no code is shared with the metric.
    λ is from ``task.truth(test)``, e is the clean exposure of ``task.clean_data(test)``.
    """
    lam = task.truth(test)["lambda_true"].to_numpy(dtype=float)
    exposure = np.asarray(task.clean_data(test).exposure, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    h = (pred - lam) - lam * np.log1p((pred - lam) / lam)
    return math.fsum((2.0 * exposure * h).tolist()) / math.fsum(exposure.tolist())


def _fit(
    key: str, task: Task, train: Dataset, test: Dataset, *, check_clean: bool
) -> dict[str, Any]:
    """Fit model `key` on `train`, predict and score `test`; record warnings and exceptions.

    Returns a dict with ``score`` (NaN on an exception or a non-finite Score),
    ``prediction_ok`` (finite and > 0 everywhere; False without a prediction),
    ``error`` (``"<type>: <message>"`` or None), ``warnings`` (``(expected,
    text)`` pairs), ``seconds`` and, with `check_clean` (the observed task), the
    A3 results: ``same_on_clean`` (the report on `test` equals that on
    ``task.clean_data(test)``) and, for the frequency, ``excess_error`` (the
    relative difference between ``report.excess`` and `_recomputed_excess`).
    """
    spec = MODELS[key]
    model = spec.build()
    fit_on, score_on = (_without_hc(train), _without_hc(test)) if spec.drop_hc else (train, test)
    evaluate = _evaluator(task, spec.target)
    entry: dict[str, Any] = {"score": math.nan, "prediction_ok": False, "error": None}
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model.fit(fit_on)
            prediction = np.asarray(model.predict(score_on), dtype=float)
            entry["prediction_ok"] = bool(np.all(np.isfinite(prediction) & (prediction > 0.0)))
            report = evaluate(prediction, on=test)
            entry["score"] = float(report.score)
            if check_clean:
                clean_test = task.clean_data(test)
                entry["same_on_clean"] = report == evaluate(prediction, on=clean_test)
                if spec.target == "frequency":
                    excess = _recomputed_excess(task, prediction, test)
                    entry["excess_error"] = abs(report.excess - excess) / abs(excess)
        except Exception as exc:  # recorded: the criteria fail on it and the table prints
            entry["error"] = f"{type(exc).__name__}: {exc}"
    if entry["error"] is None and not math.isfinite(entry["score"]):
        entry["error"] = f"non-finite Score {entry['score']}"
    if entry["error"] is not None:
        entry["score"] = math.nan
    expected = key in FLAT_MODELS
    entry["warnings"] = tuple(
        (
            expected
            and issubclass(record.category, RuntimeWarning)
            and D045_WARNING.search(str(record.message)) is not None,
            f"{record.category.__name__}: {record.message}",
        )
        for record in caught
    )
    entry["seconds"] = time.perf_counter() - start
    del model, caught
    gc.collect()  # fitted statsmodels objects hold reference cycles
    return entry


def _oracle_ok(task: Task, train: Dataset, test: Dataset) -> list[str]:
    """Return the failures of the `Oracle` on both parts: Score exactly 1, Excess exactly 0."""
    failures = []
    for target in TARGETS:
        oracle = insbench.baselines.Oracle(task, target=target).fit(train)
        for name, part in (("train", train), ("test", test)):
            report = _evaluator(task, target)(oracle.predict(part), on=part)
            if not (report.score == 1.0 and report.excess == 0.0):
                failures.append(f"{target} on {name}: Score {report.score}, Excess {report.excess}")
    return failures


def _frozen_time_score(task: Task, train: Dataset, test: Dataset) -> float:
    r"""Return the Score of the frozen-time oracle on `test` (§13.12 L4.3 (c)).

    :math:`\bar\tau` is the unweighted mean of :math:`k_i/365` over the distinct
    policies of the training part (``task.clean_data(train)``: copies do not
    count); each test policy is predicted ``World.lambda_period(x_i, τ̄, e_i)``
    with its clean features and clean exposure (``task.clean_data(test)``).
    """
    clean_train, clean_test = task.clean_data(train), task.clean_data(test)
    assert clean_train.start_date is not None
    days = insbench.timeline.days_from_dates(clean_train.start_date, "start_date")
    tau_bar = float(np.mean(insbench.timeline.years(days)))
    world = task._world  # the period truth is internal (spec §12.8)
    prediction = world.lambda_period(clean_test.X, tau_bar, clean_test.exposure)
    return float(task.evaluate(prediction, on=test).score)


# --- one world -------------------------------------------------------------------------


def _drop(row: dict[str, Any], key: str) -> float:
    """Score(clean) - Score(observed) of model `key` on the random split (NaN if one failed)."""
    return float(row["fits"][key, "clean"]["score"] - row["fits"][key, "random"]["score"])


@functools.cache
def _world_row(dgp_seed: int, n_policies: int = N_POLICIES) -> dict[str, Any]:
    """Run the §13.12 protocol in one world and return its row (cached per session).

    ``fits`` maps ``(model, version)`` to a `_fit` entry, with version
    ``"random"`` or ``"out_of_time"`` (the observed task) or ``"clean"`` (the
    twin's random split). `n_policies` exists for smoke runs on tuning worlds.
    """
    pytest.importorskip("statsmodels")
    pytest.importorskip("lightgbm")
    start = time.perf_counter()
    row: dict[str, Any] = {"fits": {}}
    task = make_task(LEVEL, n_policies=n_policies, dgp_seed=dgp_seed, seed=dgp_seed)
    card = task.card()
    shares = card.world["reference"]["shares"]
    row["vehicle_model share"] = float(shares["vehicle_model"])
    row["postcode share"] = float(shares["postcode"])
    row["hc share"] = row["vehicle_model share"] + row["postcode share"]
    row["tail on"] = card.world["severity"]["tail_threshold"] is not None
    observed = card.calibration["achieved"]["observed"]
    row["copies"] = int(observed["n_copies"])
    row["missing cells"] = float(observed["missing"]["cell_share"])
    row["changed cells"] = sum(
        sum(forms.values()) for forms in observed["errors"]["changed_cells"].values()
    )
    row["exposure artefacts"] = observed["exposure"]["full_term"] + observed["exposure"]["overlap"]
    del card
    oracle_failures: list[str] = []
    frozen: dict[str, float] = {}
    for kind in SPLIT_KINDS:
        train, test = task.split(kind, test_size=TEST_SIZE)
        if kind == "random":
            row["1 - additive"] = 1.0 - task.ceilings(on=test).additive
        oracle_failures += [f"{kind}, {text}" for text in _oracle_ok(task, train, test)]
        frozen[kind] = _frozen_time_score(task, train, test)
        models = OBSERVED_RANDOM_MODELS if kind == "random" else L41_MODELS
        for key in models:
            row["fits"][key, kind] = _fit(key, task, train, test, check_clean=True)
        del train, test
        gc.collect()
    row["oracle failures"] = tuple(oracle_failures)
    row["frozen random"], row["frozen out_of_time"] = frozen["random"], frozen["out_of_time"]
    row["L4.3c margin"] = frozen["random"] - frozen["out_of_time"]
    del task
    gc.collect()
    twin_overrides = dict(TWIN_OVERRIDES)
    twin = make_task(
        LEVEL, n_policies=n_policies, dgp_seed=dgp_seed, seed=dgp_seed, overrides=twin_overrides
    )
    twin_train, twin_test = twin.split("random", test_size=TEST_SIZE)
    for key in TWIN_MODELS:
        row["fits"][key, "clean"] = _fit(key, twin, twin_train, twin_test, check_clean=False)
    del twin, twin_train, twin_test
    gc.collect()
    for key in TWIN_MODELS:
        row[f"{key} obs"] = row["fits"][key, "random"]["score"]
        row[f"{key} clean"] = row["fits"][key, "clean"]["score"]
        row[f"{key} drop"] = _drop(row, key)
    l41_failures, a3_failures = [], []
    for (key, kind), fit in row["fits"].items():
        if kind == "clean":
            continue
        if key in L41_MODELS and fit["error"] is not None:
            l41_failures.append(f"{key}, {kind}: {fit['error']}")
        elif key in L41_MODELS and not fit["prediction_ok"]:
            l41_failures.append(f"{key}, {kind}: a prediction is not finite and > 0")
        if fit["error"] is not None:
            continue  # no report to compare; L4.1 (or the L4.2 drop, NaN) fails on it
        if not fit["same_on_clean"]:
            a3_failures.append(f"{key}, {kind}: the report differs on the clean test part")
        elif fit.get("excess_error", 0.0) > EXCESS_RTOL:
            a3_failures.append(
                f"{key}, {kind}: Excess differs from the recomputation by "
                f"{fit['excess_error']:.3g} (relative)"
            )
    row["L4.1 failures"], row["A3 failures"] = tuple(l41_failures), tuple(a3_failures)
    log = [
        (key, kind, expected, text)
        for (key, kind), fit in row["fits"].items()
        for expected, text in fit["warnings"]
    ]
    row["expected warnings"] = sum(1 for *_, expected, _ in log if expected)
    row["unexpected warnings"] = len(log) - row["expected warnings"]
    row["warnings"] = tuple(log)
    row["seconds"] = time.perf_counter() - start
    return row


TABLE_COLUMNS: Final = (
    "hc share",
    "1 - additive",
    "L4.3c margin",
    "tail on",
    *(f"{key} {what}" for key in TWIN_MODELS for what in ("obs", "clean", "drop")),
    "copies",
    "missing cells",
    "changed cells",
    "exposure artefacts",
    "expected warnings",
    "unexpected warnings",
)
"""Columns of the printed table (plus ``seconds``), in order."""


@functools.cache
def _table() -> pd.DataFrame:
    """Return the level-4 table: one row per world of `ACCEPTANCE_WORLDS_V04`."""
    return pd.DataFrame(
        [_world_row(dgp_seed) for dgp_seed in ACCEPTANCE_WORLDS_V04],
        index=pd.Index(ACCEPTANCE_WORLDS_V04, name="dgp_seed"),
    )


def _report(table: pd.DataFrame) -> str:
    """Format the table with medians, then every failure and warning, for a failure message."""
    numbers = table[[*TABLE_COLUMNS, "seconds"]].astype(float)
    medians = numbers.median()
    lines = [
        f"level {LEVEL}: {N_POLICIES:,} policies, seed = dgp_seed, test_size {TEST_SIZE}; "
        "obs = fitted and scored on the observed random split, clean = on the twin's; "
        "drop = clean - obs (L4.2 needs drop > 0); L4.3c margin = S_random - S_out_of_time "
        "of the frozen-time oracle",
        numbers.T.to_string(float_format=lambda value: f"{value:.6g}"),
        "median  " + "  ".join(f"{name} {medians[name]:.6g}" for name in numbers.columns),
    ]
    for column in ("oracle failures", "L4.1 failures", "A3 failures"):
        for dgp_seed, failures in table[column].items():
            lines.extend(f"  {dgp_seed} {column}: {text}" for text in failures)
    lines.append("warnings (expected: D-045 warnings of the flat PoissonGLM and PoissonGAM):")
    for dgp_seed, log in table["warnings"].items():
        for key, kind, expected, text in log:
            label = "expected" if expected else "UNEXPECTED"
            lines.append(f"  {dgp_seed} {key}, {kind} ({label}): {text}")
    return "\n" + "\n".join(lines)


def _failing(table: pd.DataFrame, column: str) -> list[int]:
    """Return the worlds whose tuple column `column` is not empty."""
    return [int(world) for world in table.index[table[column].map(len) > 0]]


# --- A3 --------------------------------------------------------------------------------


def test_a3_oracle_scores_exactly_one_on_every_observed_part() -> None:
    # Spec §13.12 A3: prediction = truth bit for bit, so Score 1 and Excess 0 for the three
    # targets on both parts of both splits, copies included.
    table = _table()
    failing = _failing(table, "oracle failures")
    assert not failing, f"A3: the Oracle does not score 1 in {failing}" + _report(table)


def test_a3_metrics_read_the_clean_truth() -> None:
    # Spec §13.12 A3: every evaluation on the observed test part equals that on its clean
    # data field by field, and the Excess equals the §8.1 formula from the clean truth.
    table = _table()
    failing = _failing(table, "A3 failures")
    assert not failing, f"A3: an evaluation does not read the clean truth in {failing}" + _report(
        table
    )


# --- L4.1 ------------------------------------------------------------------------------


def test_l41_baselines_run_on_real_life_data() -> None:
    # Spec §13.12 L4.1: every model fits on the observed training part and predicts the
    # observed test part of both splits without an exception, finite and > 0 everywhere.
    table = _table()
    failing = _failing(table, "L4.1 failures")
    assert not failing, f"L4.1 fails in {failing}" + _report(table)


def test_l41_fits_warn_only_about_levels_without_claims() -> None:
    # Spec §13.12 L4.1: the D-045 warnings of the flat PoissonGLM and PoissonGAM are expected;
    # no warning may come from the defect rules (D-141). As at level 3 (§12.12), any other
    # warning would fail under filterwarnings = error, so it fails here.
    table = _table()
    failing = table.index[table["unexpected warnings"] > 0].tolist()
    assert not failing, f"unexpected warnings in {failing}" + _report(table)


# --- L4.2 ------------------------------------------------------------------------------


@pytest.mark.parametrize("key", L42_MODELS)
def test_l42_defects_bite_in_18_of_20_worlds(key: str) -> None:
    # Spec §13.12 L4.2: Score(observed) < Score(clean), strictly; a failed fit (NaN) counts
    # as a world where the defects did not bite.
    table = _table()
    drops = table[f"{key} drop"]
    failing = table.index[~(drops > 0.0)].tolist()
    assert len(table) - len(failing) >= L42_MIN_WORLDS, (
        f"L4.2: {key} Score(observed) >= Score(clean) in {failing}" + _report(table)
    )


# --- L4.3 ------------------------------------------------------------------------------


def test_l43_a_hc_shares_are_at_least_008_in_every_world() -> None:
    table = _table()
    failing = table.index[~(table["hc share"] >= MIN_HC_SHARE)].tolist()
    assert not failing, f"L4.3 (a): hc share < {MIN_HC_SHARE} in {failing}" + _report(table)


def test_l43_b_interactions_carry_at_least_008_in_every_world() -> None:
    table = _table()
    failing = table.index[~(table["1 - additive"] >= MIN_STRUCTURE)].tolist()
    assert not failing, f"L4.3 (b): 1 - additive < {MIN_STRUCTURE} in {failing}" + _report(table)


def test_l43_c_frozen_time_oracle_loses_out_of_time_in_every_world() -> None:
    # Direction only: the screen threshold 0.02 of §12.12 belongs to the drift tuning.
    table = _table()
    failing = table.index[~(table["L4.3c margin"] > 0.0)].tolist()
    assert not failing, f"L4.3 (c): S_random <= S_out_of_time in {failing}" + _report(table)


def test_l43_d_tail_is_on_in_every_world() -> None:
    table = _table()
    failing = table.index[~table["tail on"].astype(bool)].tolist()
    assert not failing, f"L4.3 (d): no tail threshold in {failing}" + _report(table)


# --- A2 --------------------------------------------------------------------------------


def _distinct_policies(ids: np.ndarray) -> np.ndarray:
    """Return the policy of each record (a copy id minus the offset), repeats removed, in order."""
    policies = np.where(ids > COPY_ID_OFFSET, ids - COPY_ID_OFFSET, ids)
    _, first = np.unique(policies, return_index=True)
    return policies[np.sort(first)]


def _present_defects(task: Task, expected: tuple[str, ...]) -> list[str]:
    """Return the defects of `expected` that the observed data of `task` do not show."""
    data = task.data
    observed = task.card().calibration["achieved"]["observed"]
    absent = []
    if "missing" in expected:
        absent += [
            f"no NaN cell in the block {block.name}"
            for block in missing_blocks(data.X.columns)
            if not data.X[list(block.columns)].isna().to_numpy().any()
        ]
    if "errors" in expected:
        changed = observed["errors"]["changed_cells"]
        absent += [
            f"no changed cell in {column}"
            for column in error_columns(data.X.columns)
            if sum(changed.get(column, {}).values()) == 0
        ]
    if "duplicates" in expected and not (
        observed["n_copies"] > 0 and (data.policy_id > COPY_ID_OFFSET).any()
    ):
        absent.append("no copy record")
    if "exposure" in expected:
        absent += [
            f"no recorded days != D under {form}"
            for form in ("full_term", "overlap")
            if observed["exposure"][form] == 0
        ]
    return absent


def _a2_differences(
    level: int, overrides: dict[str, object] | None, dgp_seed: int, n_policies: int
) -> tuple[Task, list[str]]:
    """Compare a defect task with its twin (§13.12 A2).

    Returns the task (for `_present_defects`) and the outputs that differ from
    the twin's although they must be bit-identical.
    """
    task = make_task(
        level, n_policies=n_policies, dgp_seed=dgp_seed, seed=dgp_seed, overrides=overrides
    )
    twin = make_task(
        level,
        n_policies=n_policies,
        dgp_seed=dgp_seed,
        seed=dgp_seed,
        overrides={**(overrides or {}), **TWIN_OVERRIDES},
    )
    differ: list[str] = []
    clean, twin_data = task.clean_data(task.data), twin.data
    if clean != twin_data:
        differ.append("task.clean_data(task.data)")
    if not task.truth(clean).equals(twin.truth(twin_data)):
        differ.append("lambda_true, mu_true and pp_true by policy")
    if not np.array_equal(clean.claim_count, twin_data.claim_count):
        differ.append("the claim counts of the originals")
    assert task.data.claims is not None
    assert twin_data.claims is not None
    if not task.data.claims.equals(twin_data.claims):
        differ.append("the claims (amounts, claim dates)")
    assert clean.start_date is not None
    assert twin_data.start_date is not None
    if not np.array_equal(clean.start_date, twin_data.start_date):
        differ.append("the start dates")
    for kind in SPLIT_KINDS:
        parts = task.split(kind, test_size=TEST_SIZE)
        twin_parts = twin.split(kind, test_size=TEST_SIZE)
        for name, part, twin_part in zip(("train", "test"), parts, twin_parts, strict=True):
            if not np.array_equal(_distinct_policies(part.policy_id), twin_part.policy_id):
                differ.append(f"the distinct policies of the {kind} {name} part")
        if not np.array_equal(parts[1].policy_id, twin_parts[1].policy_id):
            differ.append(f"the policy_id array of the {kind} test part")
        if kind == "random" and task.ceilings(on=parts[1]) != twin.ceilings(on=twin_parts[1]):
            differ.append("the ceilings of the random test part")
    card, twin_card = task.card(), twin.card()
    if card.feature_dag != twin_card.feature_dag:
        differ.append("card.feature_dag")
    world = {key: value for key, value in card.world.items() if key != "knobs"}
    if world != {key: value for key, value in twin_card.world.items() if key != "knobs"}:
        differ.append("card.world without its knobs")
    return task, differ


@pytest.mark.parametrize("setting", list(A2_SETTINGS))
def test_a2_defects_change_only_the_observed_data(setting: str) -> None:
    # Spec §13.12 A2: the defects are present (so the check is not vacuous), and every clean
    # output is the twin's, bit for bit.
    level, overrides, expected = A2_SETTINGS[setting]
    task, differ = _a2_differences(level, overrides, A2_DGP_SEED, N_POLICIES)
    absent = _present_defects(task, expected)
    del task
    gc.collect()
    assert not absent, f"A2, {setting}: the defects are not all present: {absent}"
    assert not differ, f"A2, {setting}: outputs differ from the twin's: {differ}"


# --- frequency sanity check ------------------------------------------------------------


def _frequency_ratio(dgp_seed: int, n_policies: int) -> tuple[float, float]:
    """Return ``sum(N) / sum(e)`` and ``sum(e lambda) / sum(e)`` over the clean policies."""
    task = make_task(LEVEL, n_policies=n_policies, dgp_seed=dgp_seed, seed=dgp_seed)
    clean = task.clean_data(task.data)
    exposure = np.asarray(clean.exposure, dtype=float)
    lam = task.truth(clean)["lambda_true"].to_numpy(dtype=float)
    total = math.fsum(exposure.tolist())
    observed = float(np.sum(clean.claim_count)) / total
    expected = math.fsum((exposure * lam).tolist()) / total
    del task, clean
    gc.collect()
    return observed, expected


def test_frequency_matches_the_period_truth() -> None:
    # Spec §13.12, frequency sanity check: the claim draw against the period truth.
    observed, expected = _frequency_ratio(FREQUENCY_DGP_SEED, FREQUENCY_N_POLICIES)
    assert abs(observed / expected - 1.0) <= FREQUENCY_TOLERANCE, (
        f"level {LEVEL}, dgp_seed {FREQUENCY_DGP_SEED}: sum(N) / sum(e) = {observed:.5f}, "
        f"sum(e lambda) / sum(e) = {expected:.5f}"
    )
