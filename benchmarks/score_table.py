"""Class ceilings and Scores of the baselines by level and world: the table of every stage report.

``run`` applies the data protocol of the v0.1 acceptance test (docs/spec.md
§9) to a range of worlds: ``make_task(level, n_policies=200_000,
dgp_seed=..., seed=...)`` with ``seed = dgp_seed`` (``--seed`` fixes one
sample seed for every world instead; ``--seed 0`` is the sampling of the
tuning runs, those of D-028 and those of the revision, D-053), then
``split("random", test_size=0.2)``. On the test part it computes the class
ceilings (``Task.ceilings``: the largest Score of a linear and of an additive
model of the frequency, from the truth) and the Scores of the baselines of
each target of ``--targets``, fitted on the training part:

* ``frequency`` (the default): `Null`, `PoissonGLM`, `PoissonGAM` and
  `LightGBMPoisson`, scored by ``Task.evaluate``; at level 3 (spec §12.12)
  also `PoissonGLMM` and two diagnostic rows, ``PoissonGLM-nohc`` (the flat
  `PoissonGLM` fitted and scored without the columns ``vehicle_model`` and
  ``postcode``, dropped from ``X`` of both parts) and ``PoissonGLMM-iid``
  (``PoissonGLMM(spatial=False)``);
* ``severity``: ``Null(target="severity")`` and `GammaGLM`, scored by
  ``Task.evaluate_severity`` (spec §10.7);
* ``pure_premium``: ``Null(target="pure_premium")``, `LightGBMTweedie` and the
  products ``PoissonGLM x GammaGLM`` and ``LightGBMPoisson x GammaGLM`` of a
  frequency and a severity prediction, scored by
  ``Task.evaluate_pure_premium`` at its default power 1.5.

Each model is fitted once per world: a product reuses the predictions of its
two factors when their targets are run too, and fits them otherwise.
``--ceilings-only`` fits no model, which is what tuning the presets against
the ceiling criteria needs (0.2-0.6 s per world instead of 5-25 s). Whenever
the truth is log-linear and `PoissonGLM` is fitted, the Wald p-value of its
coefficient recovery is recorded as well, and so is that of the severity
recovery of `GammaGLM` (``coefficient_recovery(task, model,
target="severity")``) when the severity is a target and the claim amounts
have finite variance. Each line also records the five shares of
``Var_R(log λ)`` of the world (the card's ``world["reference"]["shares"]``,
spec §12.6), with ``--ceilings-only`` too (the share step of the level-3
tuning rule, spec §12.7), and, when ``X`` has hc columns, the numbers of
vehicle models and postcodes with policies and with claims (task and training
part). A frequency fit refused with a `ValueError` (or
``numpy.linalg.LinAlgError``), or failed with a `RuntimeError`, is recorded as
a NaN Score with its message; the
warnings of a frequency fit (the D-045 `RuntimeWarning` of the flat GLM about
columns without training claims, a `PoissonGLMM` that did not converge) are
recorded per model. Each world becomes one JSON line of the output file.
The run is resumable: a world already in the file with the same level, sample
seeds, overrides, models, targets and resolved knobs is skipped (lines written
before ``--targets`` existed are frequency lines; lines written before v0.3
hold no knobs and are matched without them, so after a change of a preset
start a new file). ``--seed`` with the sample seed of an acceptance world
(1000-1019, 2000-2019) is refused unless it is the one world run (D-058). Worlds run in parallel in
``--workers`` processes (spawn context), each limited to one BLAS/OpenMP
thread.

``summary`` reads such a file and prints, for each level, sample seeds,
overrides, set of models and targets, the median, minimum and maximum of the
ceilings and of the Score of each model, how many worlds meet each ceiling
criterion of the level (spec §9) and, at level 0, the GLM criteria; then the
ranking of the fitted competitors: in how many worlds each has the highest
Score, and the gap between the two best medians. For the severity and the
pure premium it adds one table per target with the same statistics, the
severity Wald criterion at level 0 (spec §10.10) and the ranking. At level 3
(and wherever overrides add hc components) the table gains the five shares and
their hc sum, and the criteria lines are L3.1 and L3.2 (in how many worlds
`PoissonGLMM` has a higher Score than the flat `PoissonGLM` and than
``PoissonGLM-nohc``, with the median, smallest and sd of the gap), L3.3 (the
hc share sum against 0.08) with the share conditions of the tuning rule, and
the spatial against the independent postcode prior. Refused and warned fits
are listed per model. Rankings are results, not acceptance criteria; the
criteria lines are for reading, ``tests/test_acceptance.py`` is the check.

Presets are tuned on ``dgp_seed`` 0-99 only; ``dgp_seed`` 1000-1019 (v0.1 and
v0.2, D-023) and 2000-2019 (v0.3, D-090) are the pre-registered acceptance
worlds and must not be used to choose knobs.

**Level 4** (v0.4, spec §13.12, Reported results and Implementation). Each
world is generated twice: the level-4 task, whose data carry defects, and its
*twin*, the same call with every defect knob at 0 (`TWIN_OVERRIDES`), which has
the identical clean truth, claims and test policies. Every model of
`LEVEL4_MODELS` (frequency) and `LEVEL4_TARGET_MODELS` (severity, pure
premium; all three targets by default at level 4) gets three Scores on the
random split: *clean→clean* (fitted on the twin's training part, scored on
its test part), *observed→observed* (fitted on the observed training part,
scored on the observed test part) and *observed→clean* (the same fit,
predicting ``task.clean_data(test)``). The drop clean→clean minus
observed→observed splits into a training side (clean→clean minus
observed→clean) and a prediction side (observed→clean minus
observed→observed). The models of `L41_MODELS` are also fitted on the
observed parts of ``split("out_of_time", 0.2)``. Each line records, besides
the fields of levels 0-3, the L4.3 quantities (the shares, ``1 - additive``,
the frozen-time oracle on both splits, the tail threshold), the `Oracle`
check on both observed splits, the realised defect statistics (the card's
``achieved["observed"]`` and `defect_shares`) and the warnings of every fit.
The summary adds the three-Score table and the L4.1, L4.2 and L4.3 lines.
``--ceilings-only`` at level 4 fits nothing and generates no twin. The six
models of L4.2 (`L42_MODELS`) and the twin are the single source for
``benchmarks/level4_tuning.py`` (the tuning rule of spec §13.10) and
``benchmarks/learning_curves.py`` at level 4.

The worlds ``dgp_seed`` 3000-3019 (v0.4, D-129) run only the protocol: level
4, ``seed = dgp_seed``, no overrides, every model and target; anything else
there is refused (exit status 2), and so is their sample seed on any other
world. The reserved worlds of v1.0, ``dgp_seed`` 4000-4019, 5000-5019 and
10000-10999 (`RESERVED_WORLDS`, D-157), are refused as worlds and as sample
seeds (exit status 2).

Usage::

    python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 99 \
        --workers 4
    python benchmarks/score_table.py run tuning.jsonl --levels 1 --first 0 --last 99 \
        --ceilings-only --overrides '{"signal_strength": 0.5}'
    python benchmarks/score_table.py run v02.jsonl --levels 0 1 2 --first 1000 --last 1019 \
        --targets frequency severity pure_premium --workers 4
    python benchmarks/score_table.py run tuning3.jsonl --levels 3 --first 0 --last 99 --seed 0 \
        --ceilings-only                 # the share step of the level-3 tuning rule (spec §12.7)
    python benchmarks/score_table.py run models3.jsonl --levels 3 --first 0 --last 19 --seed 0 \
        --workers 2                     # its step 2: the L3.2 gap on tuning worlds 0-19
    python benchmarks/score_table.py run models4.jsonl --levels 4 --first 0 --last 4 --seed 0 \
        --workers 2                     # level 4: three Scores per model, L4.1-L4.3
    python benchmarks/score_table.py run scores_0_19.jsonl --levels 0 1 2 3 4 --first 0 \
        --last 19 --seed 0              # S_ref of family_risk.py (spec §14.3.4)
    python benchmarks/score_table.py run lognormal.jsonl --levels 2 --first 0 --last 19 \
        --seed 0 --override severity_family=lognormal   # one knob off its preset
    python benchmarks/score_table.py run v04.jsonl --levels 4 --first 3000 --last 3019 \
        --workers 2                     # the v0.4 acceptance worlds, for the stage report
    python benchmarks/score_table.py summary scores.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing
import os
import re
import statistics
import sys
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

# One numerical thread per process; set before numpy is imported (also in the
# spawned workers, which import this module again and inherit the environment).
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

import insbench.baselines  # noqa: E402
import insbench.timeline  # noqa: E402
from insbench import make_task  # noqa: E402
from insbench.config import DEFECT_KNOBS, KNOB_NAMES, resolve_knobs  # noqa: E402
from insbench.corruption import error_columns  # noqa: E402
from insbench.task import Dataset  # noqa: E402

N_POLICIES = 200_000
"""Policies per world (spec §9, Data)."""
SPLIT_KIND = "random"
"""Kind of split (spec §9, Data)."""
TEST_SIZE = 0.2
"""Share of policies in the test part (spec §9, Data)."""
ACCEPTANCE_WORLDS = range(1000, 1020)
"""Pre-registered acceptance worlds of v0.1 and v0.2 (spec §9, D-023)."""
ACCEPTANCE_WORLDS_V03 = range(2000, 2020)
"""Pre-registered acceptance worlds of the v0.3 criteria (spec §12.12, D-090)."""
ACCEPTANCE_WORLDS_V04 = range(3000, 3020)
"""Pre-registered acceptance worlds of the v0.4 criteria (spec §13.12, D-129): protocol only."""
RESERVED_WORLDS = (range(4000, 4020), range(5000, 5020), range(10000, 11000))
"""Reserved worlds of v1.0 (D-157): 4000-4019, never built (D-217), the D-071 criterion (D-179)
and the family worlds. No protocol of this tool runs on them: refused as worlds and as seeds."""
MODELS = ("Null", "PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""Frequency models fitted at levels 0-2 unless ``--ceilings-only``, by class name."""
NOHC = "PoissonGLM-nohc"
"""`PoissonGLM` fitted and scored without the columns ``vehicle_model`` and ``postcode``."""
IID = "PoissonGLMM-iid"
"""``PoissonGLMM(spatial=False)``: independent postcode effects (spec §12.10)."""
NOHC_GAM = "PoissonGAM-nohc"
"""`PoissonGAM` fitted and scored without the columns ``vehicle_model`` and ``postcode``
(L4.2 model 4, spec §13.12)."""
LEVEL3_MODELS = (*MODELS, "PoissonGLMM", NOHC, IID)
"""Frequency models fitted at level 3 (spec §12.12, Reported results)."""
LEVEL4_MODELS = (*MODELS, "PoissonGLMM", NOHC, NOHC_GAM)
"""Frequency models fitted at level 4 (spec §13.12): `Null`, the flat `PoissonGLM` and
`PoissonGAM` (reported), `LightGBMPoisson`, `PoissonGLMM` and the two models without hc."""
LEVEL4_TARGET_MODELS = {
    "severity": ("Null", "GammaGLM"),
    "pure_premium": ("Null", "LightGBMTweedie"),
}
"""Severity and pure-premium models fitted at level 4 (spec §13.12, L4.1 and L4.2; no products)."""
VARIANTS: dict[str, tuple[str, dict[str, Any], bool]] = {
    NOHC: ("PoissonGLM", {}, True),
    IID: ("PoissonGLMM", {"spatial": False}, False),
    NOHC_GAM: ("PoissonGAM", {}, True),
}
"""Row names that are not class names: ``(class name, keyword arguments, drop the hc columns)``."""
TWIN_OVERRIDES: dict[str, float] = dict.fromkeys(DEFECT_KNOBS, 0.0)
"""Overrides of the twin of a task: every defect knob at 0 (spec §13.12, Data).

``missing_mechanism`` keeps its value, which does nothing at ``missing_rate`` 0. The twin
has the identical clean truth, claims and test policies (A2), so a comparison with the
twin isolates the defects."""
L42_MODELS = (
    "LightGBMPoisson",
    "PoissonGLMM",
    NOHC,
    NOHC_GAM,
    "severity/GammaGLM",
    "pure_premium/LightGBMTweedie",
)
"""The six models of criterion L4.2 (spec §13.12), as model keys (`model_target`).

`PoissonGLMM` has ``spatial=True``, `LightGBMTweedie` the power 1.5; the severity is scored by
``evaluate_severity``, the pure premium by ``evaluate_pure_premium`` at power 1.5."""
L42_REPORTED = ("PoissonGLM", "PoissonGAM")
"""The flat `PoissonGLM` and `PoissonGAM`: fitted both ways and reported, without a criterion
(near a Score of 0 their drop is noise of either sign, spec §13.12)."""
L41_MODELS = (
    "Null",
    "PoissonGLM",
    "PoissonGAM",
    "LightGBMPoisson",
    "PoissonGLMM",
    "severity/Null",
    "severity/GammaGLM",
    "pure_premium/Null",
    "pure_premium/LightGBMTweedie",
)
"""The models of criterion L4.1 (spec §13.12), fitted on the observed parts of both splits."""
SPLIT_KINDS = ("random", "out_of_time")
"""The two splits of L4.1, L4.3 (c) and the `Oracle` check at level 4 (spec §13.12)."""
L4_MIN_WINS = 18
"""L4.2: worlds out of `L4_WORLDS` with Score(observed) < Score(clean) (spec §13.12)."""
L4_WORLDS = 20
"""Number of acceptance worlds of the level-4 criteria (spec §13.12)."""
MIN_L43_HC_SHARE = 0.08
"""L4.3 (a): ``shares["vehicle_model"] + shares["postcode"]`` in every world (spec §13.12)."""
MIN_L43_STRUCTURE = 0.08
"""L4.3 (b): ``1 - additive ceiling`` of the random test part in every world (spec §13.12)."""
D045_WARNING = re.compile(r"have no claims|may not exist")
"""The two D-045 warnings of a Poisson fit (columns without training claims, an estimate that
may not exist), as in ``tests/test_acceptance.py``; expected of the flat `PoissonGLM` and
`PoissonGAM` at levels 3 and 4 (spec §13.12, L4.1)."""
HC_COLUMNS = ("vehicle_model", "postcode")
"""The high-cardinality columns of ``X`` (spec §12.3), dropped for `NOHC`."""
COMPETITORS = ("PoissonGLM", "PoissonGAM", "LightGBMPoisson", "PoissonGLMM")
"""Frequency models whose ranking the summary reports (a result, not a criterion).

`PoissonGLMM` is fitted at level 3 only, so the ranking at levels 0-2 is that of v0.2;
the diagnostic rows `NOHC` and `IID` are not competitors.
"""
TARGETS = ("frequency", "severity", "pure_premium")
"""Targets of ``--targets``, in the order they are run and reported."""
DEFAULT_TARGETS = ("frequency",)
"""Targets without ``--targets``: the frequency, as before v0.2."""
PRODUCT = " x "
"""Separator in the name of a product of a frequency and a severity model."""
TARGET_MODELS = {
    "severity": ("Null", "GammaGLM"),
    "pure_premium": (
        "Null",
        "LightGBMTweedie",
        f"PoissonGLM{PRODUCT}GammaGLM",
        f"LightGBMPoisson{PRODUCT}GammaGLM",
    ),
}
"""Models of the severity and the pure premium, by class name or product of two class names."""
TARGET_COMPETITORS = {
    "severity": ("GammaGLM",),
    "pure_premium": TARGET_MODELS["pure_premium"][1:],
}
"""Models of the severity and the pure premium whose ranking the summary reports."""
TARGET_TITLES = {
    "severity": "Severity (gamma deviance, weight e λ)",
    "pure_premium": "Pure premium (Tweedie deviance of power 1.5, weight e)",
}
"""Headings of the per-target tables of the summary."""
MIN_LINEAR_CEILING = 1.0 - 1e-6
"""Level-0 criterion: linear ceiling in each world (spec §9)."""
MIN_GLM_SCORE = 0.95
"""Level-0 criterion: PoissonGLM Score in each world (spec §9)."""
MIN_WALD_P = 0.001
"""Level-0 criterion: Wald p-value of the coefficient recovery in each world (spec §9)."""
MIN_SEVERITY_WALD_P = 0.001
"""Level-0 criterion: Wald p-value of the severity recovery in each world (spec §10.10)."""
MIN_ADDITIVE_CEILING = 0.98
"""Level-1 criterion: additive ceiling in each world (spec §9)."""
MIN_STRUCTURE_MARGIN = 0.08
"""Level 1: additive minus linear ceiling; level 2: 1 minus additive ceiling (spec §9)."""
L3_MIN_WINS = 18
"""L3.1 and L3.2: worlds out of `L3_WORLDS` in which `PoissonGLMM` must score higher (§12.12)."""
L3_WORLDS = 20
"""Number of acceptance worlds of the level-3 criteria (spec §12.12)."""
MIN_HC_SHARE = 0.08
"""L3.3: ``shares["vehicle_model"] + shares["postcode"]`` in every world (spec §12.12)."""
TUNING_MIN_HC_SHARE = 0.12
"""Level-3 tuning rule (a): smallest share sum over the tuning worlds (spec §12.7, step 1)."""
TUNING_MIN_MEDIAN_SHARE = 0.05
"""Level-3 tuning rule (b): median of each of the two hc shares (spec §12.7, step 1)."""
TUNING_MIN_L32_GAP = 0.01
"""Level-3 tuning rule: smallest L3.2 gap over tuning worlds 0-19 (spec §12.7, step 2; prov.)."""
MAX_WARNING_CHARS = 300
"""Characters kept of a warning text in an output line (a D-045 warning lists every column)."""
FIT_FAILURES = (ValueError, RuntimeError)
"""Exceptions of a fit or prediction recorded as a NaN Score with the message, not raised.

`ValueError` is a refusal (spec §12.10: e.g. ``n_fit <= k`` at small n;
``numpy.linalg.LinAlgError`` is one); `RuntimeError` a failed fit (`PoissonGLMM`
raises it when its penalised Hessian is not positive definite, seen at a few hundred
policies). The message keeps the exception type, so the two stay apart.
"""


# --- run -------------------------------------------------------------------------------


def overrides_key(overrides: dict[str, Any] | None) -> str:
    """Return a canonical JSON text of `overrides`, used to group and resume worlds.

    Parameters
    ----------
    overrides : dict or None
        Knob overrides.

    Returns
    -------
    str
        Sorted-key JSON; ``"{}"`` for no overrides.
    """
    return json.dumps(overrides or {}, sort_keys=True)


def parse_override(text: str) -> tuple[str, Any]:
    """Parse one ``--override KEY=VALUE`` (spec §14.3.8).

    Parameters
    ----------
    text : str
        ``KEY=VALUE`` with ``KEY`` in `insbench.config.KNOB_NAMES`.

    Returns
    -------
    tuple
        ``(KEY, value)``: ``VALUE`` parsed as JSON, otherwise the text itself
        (``severity_family=lognormal`` gives ``"lognormal"``,
        ``signal_strength=0.5`` gives ``0.5``).

    Raises
    ------
    argparse.ArgumentTypeError
        If there is no ``=`` or ``KEY`` is not a knob.
    """
    key, separator, value = text.partition("=")
    if not separator or key not in KNOB_NAMES:
        raise argparse.ArgumentTypeError(
            f"expected KEY=VALUE with KEY one of the knobs (insbench.config.KNOB_NAMES), "
            f"got {text!r}"
        )
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def merge_overrides(
    overrides: Mapping[str, Any] | None, pairs: Sequence[tuple[str, Any]] | None
) -> dict[str, Any] | None:
    """Return `overrides` (``--overrides``) extended by the ``--override`` `pairs`.

    Returns
    -------
    dict or None
        `overrides` unchanged (``None`` stays ``None``) without `pairs`.

    Raises
    ------
    ValueError
        If a knob gets two different values.
    """
    if not pairs:
        return None if overrides is None else dict(overrides)
    merged = dict(overrides or {})
    for key, value in pairs:
        if key in merged and merged[key] != value:
            raise ValueError(f"the knob {key!r} is overridden twice: {merged[key]!r} and {value!r}")
        merged[key] = value
    return merged


def check_override_worlds(dgp_seeds: Iterable[int]) -> None:
    """Refuse ``--override`` on the acceptance worlds of v0.1-v0.4 (D-211, spec §14.3.8).

    The protocols run on the presets only. ``--overrides`` keeps its rule of
    v0.4: a warning on 1000-1019 and 2000-2019, a refusal on 3000-3019.

    Raises
    ------
    ValueError
        If a world is in `ACCEPTANCE_WORLDS`, `ACCEPTANCE_WORLDS_V03` or
        `ACCEPTANCE_WORLDS_V04`.
    """
    acceptance = {*ACCEPTANCE_WORLDS, *ACCEPTANCE_WORLDS_V03, *ACCEPTANCE_WORLDS_V04}
    worlds = sorted(acceptance.intersection(dgp_seeds))
    if worlds:
        raise ValueError(
            f"--override does not run on the pre-registered acceptance worlds {worlds[:5]} "
            "(1000-1019, 2000-2019, 3000-3019; D-023, D-090, D-129); tune on dgp_seed 0-99"
        )


def sampling_key(seed: int | None) -> str:
    """Describe how the sample seed of a world is chosen, used to group and resume worlds.

    Parameters
    ----------
    seed : int or None
        A sample seed for every world, or ``None`` for ``seed = dgp_seed``.

    Returns
    -------
    str
        ``"seed = dgp_seed"`` or ``"seed = <seed>"``.
    """
    return "seed = dgp_seed" if seed is None else f"seed = {seed}"


def canonical_targets(targets: Iterable[str]) -> tuple[str, ...]:
    """Return `targets` without repetitions, in the order of `TARGETS`.

    Parameters
    ----------
    targets : iterable of str
        Names from `TARGETS`.

    Returns
    -------
    tuple of str
        The targets in canonical order.

    Raises
    ------
    ValueError
        If a name is not in `TARGETS` or `targets` is empty.
    """
    chosen = set(targets)
    unknown = sorted(chosen - set(TARGETS))
    if unknown:
        raise ValueError(f"targets must be among {TARGETS}, got {unknown}")
    if not chosen:
        raise ValueError("targets must name at least one target")
    return tuple(target for target in TARGETS if target in chosen)


def score_key(target: str, name: str) -> str:
    """Return the key of the Score of model `name` for `target` in an output line.

    Parameters
    ----------
    target : str
        A name from `TARGETS`.
    name : str
        A model name: a class name, or two joined by `PRODUCT`.

    Returns
    -------
    str
        The class name for the frequency (as before v0.2), ``"<target>/<name>"``
        otherwise; its seconds are under the same key with ``_s`` appended.
    """
    return name if target == "frequency" else f"{target}/{name}"


def level_models(level: int) -> tuple[str, ...]:
    """Return the frequency models fitted by default at `level`.

    Parameters
    ----------
    level : int
        Difficulty level.

    Returns
    -------
    tuple of str
        `MODELS` at levels 0-2; `LEVEL3_MODELS` at level 3; `LEVEL4_MODELS` at level 4.
    """
    if level >= 4:
        return LEVEL4_MODELS
    return LEVEL3_MODELS if level >= 3 else MODELS


def level_targets(level: int, models: Sequence[str] | None) -> tuple[str, ...]:
    """Return the targets scored by default at `level`.

    Parameters
    ----------
    level : int
        Difficulty level.
    models : sequence of str or None
        The frequency models of the run; empty for ``--ceilings-only``.

    Returns
    -------
    tuple of str
        The frequency (`DEFAULT_TARGETS`) at levels 0-3 and with
        ``--ceilings-only``; all of `TARGETS` at level 4, whose criterion L4.2
        has a severity and a pure-premium model (spec §13.12).
    """
    if level >= 4 and (models is None or len(models) > 0):
        return TARGETS
    return DEFAULT_TARGETS


def models_of_target(level: int, target: str) -> tuple[str, ...]:
    """Return the severity or pure-premium models fitted at `level`.

    Parameters
    ----------
    level : int
        Difficulty level.
    target : str
        ``"severity"`` or ``"pure_premium"``.

    Returns
    -------
    tuple of str
        `TARGET_MODELS` at levels 0-3, `LEVEL4_TARGET_MODELS` at level 4.
    """
    return (LEVEL4_TARGET_MODELS if level >= 4 else TARGET_MODELS)[target]


def make_model(name: str) -> tuple[Any, bool]:
    """Return an unfitted frequency model for row name `name` and whether it drops the hc columns.

    Parameters
    ----------
    name : str
        A class name of `insbench.baselines` or a key of `VARIANTS`.

    Returns
    -------
    tuple
        ``(model, drop_hc)``.
    """
    cls_name, kwargs, drop_hc = VARIANTS.get(name, (name, {}, False))
    return getattr(insbench.baselines, cls_name)(**kwargs), drop_hc


def without_hc(data: Any) -> Any:
    """Return `data` without the columns of `HC_COLUMNS` in ``X``; the rest is unchanged.

    Parameters
    ----------
    data : insbench.task.Dataset
        A training or test part.

    Returns
    -------
    insbench.task.Dataset
        The same policies, exposure, claim counts, claims and start dates.
    """
    dropped = [column for column in HC_COLUMNS if column in data.X.columns]
    return Dataset(
        data.policy_id,
        data.X.drop(columns=dropped),
        data.exposure,
        data.claim_count,
        claims=data.claims,
        start_date=data.start_date,
    )


def fit_frequency(name: str, train: Any, test: Any) -> tuple[Any, Any, list[str], str | None]:
    """Fit frequency model `name` on `train` and predict `test`, recording warnings and refusals.

    Parameters
    ----------
    name : str
        A row name (see `make_model`).
    train, test : insbench.task.Dataset
        The parts of the split.

    Returns
    -------
    tuple
        ``(model, prediction, warnings, error)``: the fitted model and the
        test prediction, or ``None`` for both when the fit or the prediction
        raised one of `FIT_FAILURES`; the warnings raised, as
        ``"<category>: <message>"`` texts in order; the refusal as
        ``"<exception type>: <message>"`` or ``None``.
    """
    model, drop_hc = make_model(name)
    fit_train, fit_test = (without_hc(train), without_hc(test)) if drop_hc else (train, test)
    error: str | None = None
    prediction = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model.fit(fit_train)
            prediction = model.predict(fit_test)
        except FIT_FAILURES as exc:
            error = f"{type(exc).__name__}: {exc}"
            model = None
    messages = [f"{item.category.__name__}: {item.message}" for item in caught]
    return model, prediction, messages, error


def warning_texts(messages: Sequence[str]) -> list[str]:
    """Return the distinct texts of `messages` in order, each cut to `MAX_WARNING_CHARS`.

    Parameters
    ----------
    messages : sequence of str
        Warning texts (`fit_frequency`).

    Returns
    -------
    list of str
        What an output line keeps of them.
    """
    texts = [
        text if len(text) <= MAX_WARNING_CHARS else text[:MAX_WARNING_CHARS] + "..."
        for text in messages
    ]
    return list(dict.fromkeys(texts))


def hc_statistics(train: Any, card: Any) -> dict[str, Any]:
    """Return the high-cardinality statistics of a task with hc columns.

    Parameters
    ----------
    train : insbench.task.Dataset
        The training part of the task.
    card : insbench.card.Card
        The card of the task.

    Returns
    -------
    dict
        The four counts of the card's ``calibration["achieved"]`` (labels
        with at least one policy, or one claim, in the whole task; ``None``
        without the column), then ``train_<column>s_with_claims``: the labels
        with at least one training claim (``None`` without the column; a
        missing value, NaN on an observed level-4 part, is no label). A
        label without training claims is what makes the flat GLM warn
        (D-045).
    """
    achieved = card.calibration["achieved"]
    stats: dict[str, Any] = {
        key: achieved.get(key)
        for key in (
            "vehicle_models_with_policies",
            "vehicle_models_with_claims",
            "postcodes_with_policies",
            "postcodes_with_claims",
        )
    }
    for column, key in (("vehicle_model", "vehicle_models"), ("postcode", "postcodes")):
        if column in train.X.columns:
            # A missing label (NaN on an observed level-4 part) is not a label.
            with_claims = train.X[column][train.claim_count > 0]
            stats[f"train_{key}_with_claims"] = int(with_claims.dropna().nunique())
        else:
            stats[f"train_{key}_with_claims"] = None
    return stats


def _log_linear(task: Any) -> bool:
    """Whether the truth of `task` is log-linear (linear weight 1), as recovery needs."""
    return bool(task.knobs["weights"][0] == 1.0)


def _finite_variance(task: Any) -> bool:
    """Whether the claim amounts of `task` have finite variance (no tail of index <= 2)."""
    return not (task.knobs["tail_prob"] > 0.0 and task.knobs["tail_alpha"] <= 2.0)


def score_world(
    job: tuple[int, int, int | None, dict[str, Any] | None, tuple[str, ...], tuple[str, ...]],
) -> dict[str, Any]:
    """Run the acceptance data protocol in one world: ceilings and Scores of the baselines.

    Parameters
    ----------
    job : tuple
        ``(level, dgp_seed, seed, overrides, models, targets)``; ``seed``
        ``None`` means ``seed = dgp_seed``; ``models`` are the frequency
        models, empty for the ceilings only or when the frequency is not a
        target; ``targets`` are in canonical order (`canonical_targets`).

    Returns
    -------
    dict
        One output line: ``level``, ``dgp_seed``, ``seed`` (the sample seed
        used), ``sampling`` (see `sampling_key`), ``overrides`` (canonical JSON
        text), ``models`` (the frequency models fitted), ``targets``,
        ``make_task_s``, the ceilings of the test part (``linear_ceiling``,
        ``additive_ceiling``) with ``best_constant_excess`` and
        ``ceilings_s``, the Score of each frequency model under its class name
        and the seconds its fit, prediction and evaluation took
        (``<name>_s``), the observed frequency ``sum(N) / sum(e)`` of the whole
        task, the number of test claims and, for a log-linear truth with
        `PoissonGLM` fitted, ``wald_p`` and ``wald_df``. For the severity and
        the pure premium: ``<target>_models``, the Score of each model under
        `score_key` with its seconds (for a product, the seconds of both
        factors plus the evaluation), the observed severity
        ``sum(amount) / sum(N)`` of the whole task and, for a log-linear truth
        with amounts of finite variance, ``severity/wald_p`` and
        ``severity/wald_df``. ``total_s`` is the wall time of the world.

        Since v0.3 also ``knobs``, every resolved knob of the task (part of
        the resume key, so a line computed before a preset changed is not
        reused), ``shares``, the five shares of ``Var_R(log λ)`` of the
        world (the card's ``world["reference"]["shares"]``, spec §12.6), and,
        when ``X`` has a column of `HC_COLUMNS`, ``hc`` (`hc_statistics`).
        Frequency models are named as in `make_model`. A refused or failed
        fit (`FIT_FAILURES` from fit or predict), or one whose Score is not
        finite, has the Score NaN and ``<name>_error``; a fit that warned
        has ``<name>_warnings`` (the number of warnings) and
        ``<name>_warning_texts`` (`warning_texts`);
        a `PoissonGLMM` has ``<name>_converged`` and
        ``<name>_variance_components``.
    """
    level, dgp_seed, seed, overrides, models, targets = job
    if level >= 4:
        return score_world_v04(job)
    sample_seed = dgp_seed if seed is None else seed
    world_start = start = time.perf_counter()
    task = make_task(
        level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=sample_seed, overrides=overrides
    )
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    row: dict[str, Any] = {
        "level": level,
        "dgp_seed": dgp_seed,
        "seed": sample_seed,
        "sampling": sampling_key(seed),
        "overrides": overrides_key(overrides),
        "knobs": resolve_knobs(level, overrides).to_dict(),
        "models": list(models),
        "targets": list(targets),
        "make_task_s": round(time.perf_counter() - start, 3),
    }
    start = time.perf_counter()
    ceilings = task.ceilings(on=test)
    row["linear_ceiling"] = ceilings.linear
    row["additive_ceiling"] = ceilings.additive
    row["best_constant_excess"] = ceilings.best_constant_excess
    row["ceilings_s"] = round(time.perf_counter() - start, 3)
    card = task.card()
    row["shares"] = dict(card.world["reference"]["shares"])
    if any(column in train.X.columns for column in HC_COLUMNS):
        row["hc"] = hc_statistics(train, card)
    del card
    # Test predictions of the factors of the products, with the seconds they took.
    factors: dict[str, tuple[Any, float]] = {}
    needed = {
        factor
        for name in (TARGET_MODELS["pure_premium"] if "pure_premium" in targets else ())
        if PRODUCT in name
        for factor in name.split(PRODUCT)
    }
    for name in models:
        start = time.perf_counter()
        model, prediction, messages, error = fit_frequency(name, train, test)
        if error is None:
            row[name] = task.evaluate(prediction, on=test).score
            if not math.isfinite(row[name]):
                row[f"{name}_error"] = f"non-finite Score {row[name]}"
                row[name] = math.nan
        else:
            row[name] = math.nan
            row[f"{name}_error"] = error
        row[f"{name}_s"] = round(time.perf_counter() - start, 3)
        if messages:
            row[f"{name}_warnings"] = len(messages)
            row[f"{name}_warning_texts"] = warning_texts(messages)
        if name == "PoissonGLM" and model is not None and _log_linear(task):
            try:
                recovery = insbench.baselines.coefficient_recovery(task, model)
            except ValueError as exc:  # e.g. refused with hc columns (spec §12.6)
                row["wald_error"] = f"{type(exc).__name__}: {exc}"
            else:
                row["wald_p"] = recovery.p_value
                row["wald_df"] = recovery.df
        if isinstance(model, insbench.baselines.PoissonGLMM):
            row[f"{name}_converged"] = bool(model.converged)
            row[f"{name}_variance_components"] = {
                key: float(value) for key, value in model.variance_components.items()
            }
        if name in needed:
            factors[name] = (prediction, row[f"{name}_s"])
        del model, prediction
        gc.collect()  # fitted statsmodels objects hold reference cycles
    if "severity" in targets:
        row["severity_models"] = list(TARGET_MODELS["severity"])
        for name in TARGET_MODELS["severity"]:
            start = time.perf_counter()
            cls = getattr(insbench.baselines, name)
            model = cls(target="severity") if name == "Null" else cls()
            model.fit(train)
            prediction = model.predict(test)
            key = score_key("severity", name)
            row[key] = task.evaluate_severity(prediction, on=test).score
            row[f"{key}_s"] = round(time.perf_counter() - start, 3)
            if name == "GammaGLM" and _log_linear(task) and _finite_variance(task):
                recovery = insbench.baselines.coefficient_recovery(task, model, target="severity")
                row["severity/wald_p"] = recovery.p_value
                row["severity/wald_df"] = recovery.df
            if name in needed:
                factors[name] = (prediction, row[f"{key}_s"])
            del model
            gc.collect()
    if "pure_premium" in targets:
        row["pure_premium_models"] = list(TARGET_MODELS["pure_premium"])
        for name in TARGET_MODELS["pure_premium"]:
            key = score_key("pure_premium", name)
            if PRODUCT in name:
                parts = name.split(PRODUCT)
                for part in parts:
                    if part not in factors:  # its target is not run: fit it for the product
                        start = time.perf_counter()
                        model = getattr(insbench.baselines, part)().fit(train)
                        factors[part] = (model.predict(test), time.perf_counter() - start)
                        del model
                        gc.collect()
                start = time.perf_counter()
                if factors[parts[0]][0] is None:  # a refused frequency fit
                    row[key] = math.nan
                else:
                    prediction = factors[parts[0]][0] * factors[parts[1]][0]
                    row[key] = task.evaluate_pure_premium(prediction, on=test).score
                seconds = time.perf_counter() - start + sum(factors[part][1] for part in parts)
                row[f"{key}_s"] = round(seconds, 3)
                continue
            start = time.perf_counter()
            cls = getattr(insbench.baselines, name)
            model = cls(target="pure_premium") if name == "Null" else cls()
            model.fit(train)
            row[key] = task.evaluate_pure_premium(model.predict(test), on=test).score
            row[f"{key}_s"] = round(time.perf_counter() - start, 3)
            del model
            gc.collect()
    data = task.data
    row["observed_frequency"] = float(data.claim_count.sum() / data.exposure.sum())
    row["n_test_claims"] = int(test.claim_count.sum())
    if data.claims is not None and ("severity" in targets or "pure_premium" in targets):
        row["observed_severity"] = float(data.claims["amount"].sum() / data.claim_count.sum())
    row["total_s"] = round(time.perf_counter() - world_start, 3)
    return row


# --- level 4 ---------------------------------------------------------------------------


def model_target(key: str) -> tuple[str, str]:
    """Split a model key into its target and its row name.

    Parameters
    ----------
    key : str
        A model key: a frequency row name (`make_model`) or ``"<target>/<name>"``
        (`score_key`).

    Returns
    -------
    tuple of str
        ``(target, name)``.

    Examples
    --------
    >>> model_target("PoissonGLM-nohc"), model_target("severity/GammaGLM")
    (('frequency', 'PoissonGLM-nohc'), ('severity', 'GammaGLM'))
    """
    target, separator, name = key.partition("/")
    return (target, name) if separator else ("frequency", key)


def make_target_model(key: str) -> tuple[Any, bool]:
    """Return an unfitted model for model key `key` and whether it drops the hc columns.

    Parameters
    ----------
    key : str
        A model key (`model_target`).

    Returns
    -------
    tuple
        ``(model, drop_hc)``: `make_model` for the frequency; for the other
        targets ``Null(target=...)`` or the class with its defaults.
    """
    target, name = model_target(key)
    if target == "frequency":
        return make_model(name)
    cls = getattr(insbench.baselines, name)
    return (cls(target=target) if name == "Null" else cls()), False


def evaluator(task: Any, target: str) -> Callable[..., Any]:
    """Return the evaluation method of `task` for `target`."""
    methods: dict[str, Callable[..., Any]] = {
        "frequency": task.evaluate,
        "severity": task.evaluate_severity,
        "pure_premium": task.evaluate_pure_premium,
    }
    return methods[target]


def is_defect_task(task: Any) -> bool:
    """Whether `task` is a defect task: at least one defect knob positive (spec §13)."""
    return any(task.knobs[name] > 0.0 for name in DEFECT_KNOBS)


def warning_kind(text: str) -> str:
    """Return ``"D-045"`` for a D-045 warning text (`D045_WARNING`), ``"other"`` otherwise.

    Parameters
    ----------
    text : str
        A warning as ``"<category>: <message>"``.

    Returns
    -------
    str
        The kind of the warning.

    Examples
    --------
    >>> warning_kind("RuntimeWarning: PoissonGLM: the training policies of 3 columns have no "
    ...              "claims")
    'D-045'
    >>> warning_kind("RuntimeWarning: PoissonGLMM: no convergence after 200 updates")
    'other'
    """
    if text.startswith("RuntimeWarning: ") and D045_WARNING.search(text) is not None:
        return "D-045"
    return "other"


def fit_and_score(
    key: str, task: Any, train: Any, test: Any, *, clean_test: Any = None
) -> dict[str, Any]:
    """Fit model `key` on `train`, predict `test`, score it; record every warning and exception.

    Parameters
    ----------
    key : str
        A model key (`model_target`); a name of `VARIANTS` that drops the hc
        columns is fitted and predicted on the parts without them (`without_hc`).
    task : insbench.Task
        The task of the parts.
    train, test : insbench.Dataset
        A split of `task`.
    clean_test : insbench.Dataset, optional
        ``task.clean_data(test)``: the same fit also predicts it, and the
        prediction is scored on `test` (the observed→clean Score, spec
        §13.12). Row-aligned with `test`, which holds no copies.

    Returns
    -------
    dict
        ``score`` (the Score of the target's evaluation; NaN on an error),
        ``observed_to_clean`` (with `clean_test`; NaN when the observed fit
        failed, or when predicting `clean_test` raised or gave a non-finite
        Score, which ``observed_to_clean_error`` then records apart from
        ``error``: the observed Score and ``prediction_ok`` stay those of the
        observed fit), ``prediction_ok`` (every
        test prediction finite and > 0, L4.1; ``None`` if there is none),
        ``seconds`` (fit, predictions and evaluations), ``warnings`` (the
        distinct texts ``"<category>: <message>"`` cut to `MAX_WARNING_CHARS`,
        with ``" (xk)"`` for a repeated one), ``n_warnings``, ``error``
        (``"<type>: <message>"``, only when one was raised or a Score is not
        finite) and, for `PoissonGLMM`, ``converged`` and
        ``variance_components``. Every exception is recorded, not raised, so
        a long run goes on (as ``drift_table.py``, D-122).
    """
    target, _ = model_target(key)
    evaluate = evaluator(task, target)
    entry: dict[str, Any] = {"score": math.nan, "prediction_ok": None}
    if clean_test is not None:
        entry["observed_to_clean"] = math.nan
    model, drop_hc = make_target_model(key)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model.fit(without_hc(train) if drop_hc else train)
            prediction = np.asarray(model.predict(without_hc(test) if drop_hc else test), float)
            entry["prediction_ok"] = bool(np.all(np.isfinite(prediction) & (prediction > 0.0)))
            entry["score"] = float(evaluate(prediction, on=test).score)
        except Exception as exc:  # recorded; the summary lists it
            entry["error"] = f"{type(exc).__name__}: {exc}"[:MAX_WARNING_CHARS]
        if clean_test is not None and "error" not in entry:
            # Report only: a failure here is kept apart, so it never touches the observed
            # Score, prediction_ok or the L4.1 and L4.2 verdicts that read them.
            try:
                part = without_hc(clean_test) if drop_hc else clean_test
                to_clean = float(evaluate(model.predict(part), on=test).score)
                if math.isfinite(to_clean):
                    entry["observed_to_clean"] = to_clean
                else:
                    entry["observed_to_clean_error"] = f"non-finite Score {to_clean}"
            except Exception as exc:  # recorded; the summary lists it
                text = f"{type(exc).__name__}: {exc}"[:MAX_WARNING_CHARS]
                entry["observed_to_clean_error"] = text
    entry["seconds"] = round(time.perf_counter() - start, 3)
    if "error" not in entry and not math.isfinite(entry["score"]):
        entry["error"] = f"non-finite Score {entry['score']}"
    if "error" in entry:
        entry["score"] = math.nan
    counts = Counter(
        warning_texts([f"{item.category.__name__}: {item.message}"])[0] for item in caught
    )
    entry["warnings"] = [text if k == 1 else f"{text} (x{k})" for text, k in counts.items()]
    entry["n_warnings"] = len(caught)
    if isinstance(model, insbench.baselines.PoissonGLMM) and "error" not in entry:
        entry["converged"] = bool(model.converged)
        entry["variance_components"] = {
            name: float(value) for name, value in model.variance_components.items()
        }
    del model, caught
    gc.collect()  # fitted statsmodels objects hold reference cycles
    return entry


def mean_start_time(data: Any) -> float:
    r"""Return the unweighted mean of :math:`k_i / 365` over the rows of `data` (spec §12.8).

    Parameters
    ----------
    data : insbench.Dataset
        A dataset with start dates.

    Returns
    -------
    float
        The mean start time in years since 2021-01-01.
    """
    days = insbench.timeline.days_from_dates(data.start_date, "start_date")
    return float(np.mean(insbench.timeline.years(days)))


def frozen_time_scores(task: Any) -> dict[str, Any]:
    r"""Return the Scores of the frozen-time oracle on both splits (L4.3 (c), spec §13.12).

    For each split kind :math:`s`: :math:`\bar\tau_s` is the unweighted mean of
    :math:`k_i/365` over the distinct policies of the training part
    (``task.clean_data(train)``: copies do not count); each test policy is
    predicted ``World.lambda_period(x_i, τ̄_s, e_i)`` with its clean features
    and clean exposure (``task.clean_data(test)``); :math:`S_s` is
    ``task.evaluate(prediction, on=test).score``.

    Parameters
    ----------
    task : insbench.Task
        Any task (``clean_data`` returns the task's own values without defects).

    Returns
    -------
    dict
        ``random`` and ``out_of_time`` (the Scores), ``margin`` (random minus
        out of time; the criterion is margin > 0) and ``mean_start`` (per
        split, :math:`\bar\tau_s` of the training part).
    """
    scores: dict[str, Any] = {"mean_start": {}}
    world = task._world  # the period truth is internal (spec §12.8)
    for kind in SPLIT_KINDS:
        train, test = task.split(kind, test_size=TEST_SIZE)
        tau_bar = mean_start_time(task.clean_data(train))
        clean_test = task.clean_data(test)
        prediction = world.lambda_period(clean_test.X, tau_bar, clean_test.exposure)
        scores[kind] = float(task.evaluate(prediction, on=test).score)
        scores["mean_start"][kind] = tau_bar
    scores["margin"] = scores["random"] - scores["out_of_time"]
    return scores


def oracle_scores(task: Any) -> dict[str, dict[str, float]]:
    """Return the `Oracle` Score of every target on the test part of both splits.

    Parameters
    ----------
    task : insbench.Task
        Any task; on observed parts the `Oracle` predicts the clean truth by id,
        so every Score is exactly 1 (spec §13.3, A3).

    Returns
    -------
    dict
        Split kind to target to Score.
    """
    scores: dict[str, dict[str, float]] = {}
    for kind in SPLIT_KINDS:
        train, test = task.split(kind, test_size=TEST_SIZE)
        scores[kind] = {}
        for target in TARGETS:
            oracle = insbench.baselines.Oracle(task, target=target).fit(train)
            scores[kind][target] = float(
                evaluator(task, target)(oracle.predict(test), on=test).score
            )
    return scores


def defect_shares(task: Any, card: Any) -> dict[str, dict[str, float]]:
    """Return the realised share of each defect against its rate (spec §13.10, Tuning rule step 1).

    Parameters
    ----------
    task : insbench.Task
        The task.
    card : insbench.Card
        Its card.

    Returns
    -------
    dict
        For each positive defect knob, ``{"realised", "expected", "relative"}``
        with ``relative = realised / expected - 1``: ``missing``, the card's
        ``achieved["observed"]["missing"]["cell_share"]`` against
        ``missing_rate``; ``errors``, the selected cells
        (``Observed.statistics.selected_cells``, no-ops included) over
        :math:`n` times the number of eligible columns of spec §13.4, against
        ``error_rate``; ``duplicates``, ``n_copies`` over :math:`n` against
        ``duplicate_rate``; ``exposure``, ``selected_artefacts`` over
        :math:`n` against ``exposure_error_rate``. Empty without defects.
    """
    observed = task._observed  # the selections are not in the card (spec §13.3)
    if observed is None:
        return {}
    statistics_ = observed.statistics
    knobs = task.knobs
    n = task.n_policies
    realised: dict[str, tuple[float, float]] = {}
    if knobs["missing_rate"] > 0.0:
        cell_share = card.calibration["achieved"]["observed"]["missing"]["cell_share"]
        realised["missing"] = (float(cell_share), knobs["missing_rate"])
    if knobs["error_rate"] > 0.0:
        cells = n * len(error_columns(observed.X.columns))
        realised["errors"] = (sum(statistics_.selected_cells.values()) / cells, knobs["error_rate"])
    if knobs["duplicate_rate"] > 0.0:
        realised["duplicates"] = (statistics_.n_copies / n, knobs["duplicate_rate"])
    if knobs["exposure_error_rate"] > 0.0:
        realised["exposure"] = (statistics_.selected_artefacts / n, knobs["exposure_error_rate"])
    return {
        name: {"realised": value, "expected": rate, "relative": value / rate - 1.0}
        for name, (value, rate) in realised.items()
    }


def level4_keys(models: Sequence[str], targets: Sequence[str]) -> tuple[str, ...]:
    """Return the model keys of a level-4 world: the frequency models, then the other targets'.

    Parameters
    ----------
    models : sequence of str
        Frequency models (row names); ignored without the frequency target.
    targets : sequence of str
        Targets in canonical order.

    Returns
    -------
    tuple of str
        Model keys (`model_target`).
    """
    keys = list(models) if "frequency" in targets else []
    for target in targets:
        if target != "frequency":
            keys.extend(score_key(target, name) for name in LEVEL4_TARGET_MODELS[target])
    return tuple(keys)


def score_world_v04(
    job: tuple[int, int, int | None, dict[str, Any] | None, tuple[str, ...], tuple[str, ...]],
) -> dict[str, Any]:
    """Run the level-4 protocol in one world: the task, its twin and three Scores per model.

    Parameters
    ----------
    job : tuple
        ``(level, dgp_seed, seed, overrides, models, targets)`` as for
        `score_world`, with level 4.

    Returns
    -------
    dict
        One output line with the fields of `score_world` (the Scores at the
        top level are observed→observed on the random split, with
        ``<key>_s``, ``<key>_warnings``, ``<key>_warning_texts`` and
        ``<key>_error`` as at level 3; ``observed_frequency`` is that of the
        clean policies) and ``level4``:

        * ``models``: per model key (`level4_keys`), ``observed`` (the
          `fit_and_score` entry of the observed random split, with
          ``observed_to_clean``), ``clean`` (the twin's random split, the
          clean→clean Score) and, for `L41_MODELS`, ``out_of_time`` (the
          observed out-of-time split);
        * ``frozen_oracle`` (`frozen_time_scores`), ``oracle``
          (`oracle_scores`) and ``oracle_ok`` (every Score exactly 1);
        * ``tail_threshold`` (the card's ``world["severity"]``),
          ``observed`` (the card's ``achieved["observed"]``),
          ``defect_shares`` (`defect_shares`), ``n_records``,
          ``n_test_claims_out_of_time`` and ``twin_make_task_s``.
    """
    level, dgp_seed, seed, overrides, models, targets = job
    sample_seed = dgp_seed if seed is None else seed
    world_start = start = time.perf_counter()
    task = make_task(
        level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=sample_seed, overrides=overrides
    )
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    row: dict[str, Any] = {
        "level": level,
        "dgp_seed": dgp_seed,
        "seed": sample_seed,
        "sampling": sampling_key(seed),
        "overrides": overrides_key(overrides),
        "knobs": resolve_knobs(level, overrides).to_dict(),
        "models": list(models),
        "targets": list(targets),
        "make_task_s": round(time.perf_counter() - start, 3),
    }
    for target in targets:
        if target != "frequency":
            row[f"{target}_models"] = list(LEVEL4_TARGET_MODELS[target])
    start = time.perf_counter()
    ceilings = task.ceilings(on=test)
    row["linear_ceiling"] = ceilings.linear
    row["additive_ceiling"] = ceilings.additive
    row["best_constant_excess"] = ceilings.best_constant_excess
    row["ceilings_s"] = round(time.perf_counter() - start, 3)
    card = task.card()
    row["shares"] = dict(card.world["reference"]["shares"])
    if any(column in train.X.columns for column in HC_COLUMNS):
        row["hc"] = hc_statistics(train, card)
    level4: dict[str, Any] = {
        "tail_threshold": card.world["severity"]["tail_threshold"],
        "observed": card.calibration["achieved"]["observed"],
        "defect_shares": defect_shares(task, card),
        "n_records": len(task.data),
    }
    del card
    level4["frozen_oracle"] = frozen_time_scores(task)
    level4["oracle"] = oracle_scores(task)
    level4["oracle_ok"] = all(
        score == 1.0 for scores in level4["oracle"].values() for score in scores.values()
    )
    keys = level4_keys(models, targets)
    results: dict[str, dict[str, Any]] = {key: {} for key in keys}
    clean_test = task.clean_data(test)
    for key in keys:
        entry = fit_and_score(key, task, train, test, clean_test=clean_test)
        results[key]["observed"] = entry
        row[key] = entry["score"]
        row[f"{key}_s"] = entry["seconds"]
        if entry["n_warnings"]:
            row[f"{key}_warnings"] = entry["n_warnings"]
            row[f"{key}_warning_texts"] = entry["warnings"]
        if "error" in entry:
            row[f"{key}_error"] = entry["error"]
        if "converged" in entry:
            row[f"{key}_converged"] = entry["converged"]
            row[f"{key}_variance_components"] = entry["variance_components"]
    if any(key in L41_MODELS for key in keys):
        oot_train, oot_test = task.split("out_of_time", test_size=TEST_SIZE)
        level4["n_test_claims_out_of_time"] = int(oot_test.claim_count.sum())
        for key in keys:
            if key in L41_MODELS:
                results[key]["out_of_time"] = fit_and_score(key, task, oot_train, oot_test)
        del oot_train, oot_test
    clean = task.clean_data(task.data)
    row["observed_frequency"] = float(clean.claim_count.sum() / clean.exposure.sum())
    row["n_test_claims"] = int(test.claim_count.sum())
    if clean.claims is not None and ("severity" in targets or "pure_premium" in targets):
        row["observed_severity"] = float(clean.claims["amount"].sum() / clean.claim_count.sum())
    del task, train, test, clean_test, clean
    gc.collect()
    if keys:
        start = time.perf_counter()
        twin_overrides = {**(overrides or {}), **TWIN_OVERRIDES}
        twin = make_task(
            level,
            n_policies=N_POLICIES,
            dgp_seed=dgp_seed,
            seed=sample_seed,
            overrides=twin_overrides,
        )
        level4["twin_make_task_s"] = round(time.perf_counter() - start, 3)
        twin_train, twin_test = twin.split(SPLIT_KIND, test_size=TEST_SIZE)
        for key in keys:
            results[key]["clean"] = fit_and_score(key, twin, twin_train, twin_test)
        del twin, twin_train, twin_test
        gc.collect()
    level4["models"] = results
    row["level4"] = level4
    row["total_s"] = round(time.perf_counter() - world_start, 3)
    return row


def row_targets(row: dict[str, Any]) -> tuple[str, ...]:
    """Return the targets of an output line; lines written before ``--targets`` have the frequency.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple of str
        The targets of the line, in canonical order.
    """
    return tuple(row.get("targets", DEFAULT_TARGETS))


def target_models(row: dict[str, Any], target: str) -> tuple[str, ...]:
    """Return the models of an output line for `target`.

    Parameters
    ----------
    row : dict
        An output line of ``run``.
    target : str
        A name from `TARGETS`.

    Returns
    -------
    tuple of str
        ``models`` for the frequency, ``<target>_models`` otherwise; empty if
        the line has no such target.
    """
    if target == "frequency":
        return tuple(row["models"])
    return tuple(row.get(f"{target}_models", ()))


def check_reserved(seed: int | None, dgp_seeds: Iterable[int]) -> None:
    """Refuse the reserved worlds of v1.0 as worlds and as sample seeds (D-157).

    Parameters
    ----------
    seed : int or None
        The sample seed of every world, or ``None`` for ``seed = dgp_seed``.
    dgp_seeds : iterable of int
        The worlds of the run.

    Raises
    ------
    ValueError
        If `seed` or a world of `dgp_seeds` is in `RESERVED_WORLDS`.
    """
    values = {*dgp_seeds, *(() if seed is None else (seed,))}
    reserved = sorted(value for value in values if any(value in r for r in RESERVED_WORLDS))
    if reserved:
        shown = ", ".join(map(str, reserved[:5])) + (", ..." if len(reserved) > 5 else "")
        raise ValueError(
            f"{shown}: reserved worlds of v1.0 (4000-4019, 5000-5019, 10000-10999; D-157), "
            "used only by their registered acceptance tests; tune on dgp_seed 0-99"
        )


def check_sample_seed(seed: int | None, dgp_seeds: Iterable[int]) -> None:
    """Refuse the sample seed of an acceptance world on any other world (D-058, D-090).

    A portfolio is a function of its sample seed (D-058), so ``--seed 2000`` on
    a tuning world would draw the portfolio of acceptance world 2000; spec
    §12.12 allows only seeds that are "neither acceptance worlds nor
    acceptance seeds" for tuning. The protocol itself (``seed = dgp_seed``,
    or ``--seed`` equal to the one world run) is allowed.

    Parameters
    ----------
    seed : int or None
        The sample seed of every world, or ``None`` for ``seed = dgp_seed``.
    dgp_seeds : iterable of int
        The worlds of the run.

    Raises
    ------
    ValueError
        If `seed` is in `ACCEPTANCE_WORLDS`, `ACCEPTANCE_WORLDS_V03` or
        `ACCEPTANCE_WORLDS_V04` and a world of `dgp_seeds` differs from it.
    """
    if seed is None or not any(
        seed in worlds
        for worlds in (ACCEPTANCE_WORLDS, ACCEPTANCE_WORLDS_V03, ACCEPTANCE_WORLDS_V04)
    ):
        return
    others = sorted(set(dgp_seeds) - {seed})
    if others:
        shown = ", ".join(map(str, others[:5])) + (", ..." if len(others) > 5 else "")
        raise ValueError(
            f"seed {seed} is the sample seed of a pre-registered acceptance world (D-023, "
            f"D-058, D-090, D-129): it is used only with dgp_seed {seed}, not with dgp_seed "
            f"{shown}; tune with seed 0"
        )


def check_protocol_v04(
    levels: Iterable[int],
    dgp_seeds: Iterable[int],
    *,
    seed: int | None,
    overrides: Mapping[str, Any] | None,
    models: Sequence[str] | None,
    targets: Sequence[str] | None,
) -> None:
    """Refuse anything but the level-4 protocol on the v0.4 acceptance worlds (D-129, D-090).

    The worlds ``dgp_seed`` 3000-3019 are scored only by the protocol of spec
    §13.12: level 4, ``seed = dgp_seed``, the preset (no overrides), every
    model and every target. Tuning options there could choose knobs on the
    acceptance worlds; levels 0-3 have their own worlds.

    Parameters
    ----------
    levels : iterable of int
        Levels of the run.
    dgp_seeds : iterable of int
        Worlds of the run.
    seed : int or None
        The sample seed of every world, or ``None`` for ``seed = dgp_seed``.
    overrides : mapping or None
        Knob overrides of the run.
    models : sequence of str or None
        Frequency models of the run: ``None`` for the level's default, empty
        for ``--ceilings-only``.
    targets : sequence of str or None
        Targets of the run, ``None`` for the level's default.

    Raises
    ------
    ValueError
        If a world of `dgp_seeds` is in `ACCEPTANCE_WORLDS_V04` and the run
        is not the protocol.
    """
    worlds = sorted(set(dgp_seeds) & set(ACCEPTANCE_WORLDS_V04))
    if not worlds:
        return
    used = [
        text
        for text, on in (
            ("a level other than 4", any(level != 4 for level in levels)),
            ("a sample seed other than the dgp_seed", seed is not None and seed not in worlds),
            ("a sample seed shared by several worlds", seed is not None and len(worlds) > 1),
            ("overrides", bool(overrides)),
            ("--ceilings-only", models is not None and not models),
            ("other models", bool(models) and tuple(models or ()) != LEVEL4_MODELS),
            ("a subset of the targets", targets is not None and tuple(targets) != TARGETS),
        )
        if on
    ]
    if used:
        raise ValueError(
            f"dgp_seed {seed_ranges(worlds)} are the pre-registered acceptance worlds of v0.4 "
            f"(D-129): they are run with the level-4 protocol only, not with {', '.join(used)}; "
            "tune on dgp_seed 0-99"
        )


def resume_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return what identifies a world of an output file: equal keys are the same computation.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple
        ``(level, dgp_seed, sampling, overrides, models, targets, knobs)``,
        where ``targets`` pairs each target of the line with its models. A line
        written before ``--targets`` has the targets ``("frequency",)``, so
        frequency runs extend such files as before. ``knobs`` is the canonical
        JSON of the resolved knobs (lines since v0.3), so a line computed
        before a preset changed is not reused; a line without them has
        ``""``, and `run` still resumes it (`run` checks both keys).
    """
    targets = tuple(
        (target, target_models(row, target)) for target in row_targets(row) if target != "frequency"
    )
    return (
        row["level"],
        row["dgp_seed"],
        row["sampling"],
        row["overrides"],
        tuple(row["models"]),
        ("frequency" in row_targets(row), targets),
        json.dumps(row["knobs"], sort_keys=True) if "knobs" in row else "",
    )


def read_rows(path: str) -> list[dict[str, Any]]:
    """Read the JSON lines of `path`; a missing file has no rows.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    list of dict
        One dict per world.

    Raises
    ------
    ValueError
        If a line was written by the version of this script before the class
        ceilings (it has no ``linear_ceiling``): its truth is not the
        current one, so the file cannot be extended or summarised.
    """
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for number, row in enumerate(rows, start=1):
        if "linear_ceiling" not in row:
            raise ValueError(
                f"{path}, row {number}: written by an older version of this script "
                "(no class ceilings, a different truth); start a new file"
            )
    return rows


def run(
    path: str,
    levels: Iterable[int],
    dgp_seeds: Iterable[int],
    overrides: dict[str, Any] | None,
    workers: int,
    *,
    seed: int | None = None,
    models: Sequence[str] | None = None,
    targets: Sequence[str] | None = None,
) -> int:
    """Score every missing world and append it to `path`.

    Parameters
    ----------
    path : str
        Output file (JSON lines), created if missing.
    levels : iterable of int
        Levels to run.
    dgp_seeds : iterable of int
        Worlds to run at each level.
    overrides : dict or None
        Knob overrides applied at every level.
    workers : int
        Number of worker processes; 1 runs in this process.
    seed : int, optional
        Sample seed of every world; by default ``seed = dgp_seed``.
    models : sequence of str, optional
        Frequency models to fit, by row name (`make_model`); empty for the
        ceilings only; by default those of `level_models` for each level.
        Ignored (none is scored) when the frequency is not among `targets`.
    targets : sequence of str, optional
        Targets to score, from `TARGETS`; by default those of `level_targets`
        (the frequency at levels 0-3 and with ``--ceilings-only``, all three
        at level 4). The models of the severity and the pure premium are those
        of `models_of_target`.

    Returns
    -------
    int
        Number of worlds scored by this call.

    Raises
    ------
    ValueError
        If a world or `seed` is a reserved world of v1.0 (`check_reserved`),
        `seed` is the sample seed of an acceptance world and another world
        is run with it (`check_sample_seed`), or the run is not the protocol
        on the worlds 3000-3019 (`check_protocol_v04`), before anything is
        computed.
    """
    seeds = list(dgp_seeds)
    levels = list(levels)
    check_reserved(seed, seeds)
    check_sample_seed(seed, seeds)
    explicit = None if targets is None else canonical_targets(targets)
    check_protocol_v04(
        levels, seeds, seed=seed, overrides=overrides, models=models, targets=explicit
    )
    key = overrides_key(overrides)
    sampling = sampling_key(seed)
    done = {resume_key(row) for row in read_rows(path)}
    jobs = []
    for level in levels:
        chosen = level_targets(level, models) if explicit is None else explicit
        template: dict[str, Any] = {
            "sampling": sampling,
            "overrides": key,
            "targets": list(chosen),
        }
        for target in chosen:
            if target != "frequency":
                template[f"{target}_models"] = list(models_of_target(level, target))
        knobs = resolve_knobs(level, overrides).to_dict()
        fitted: tuple[str, ...] = ()
        if "frequency" in chosen:
            fitted = level_models(level) if models is None else tuple(models)
        for dgp_seed in seeds:
            line = {**template, "level": level, "dgp_seed": dgp_seed, "models": list(fitted)}
            older = resume_key(line)  # a line written before the knobs were recorded
            line["knobs"] = knobs
            if resume_key(line) not in done and older not in done:
                jobs.append((level, dgp_seed, seed, overrides, fitted, chosen))
    if overrides and set(seeds) & set(ACCEPTANCE_WORLDS):
        print(
            "warning: overrides on the acceptance worlds 1000-1019; never tune on them (D-023)",
            file=sys.stderr,
        )
    if overrides and set(seeds) & set(ACCEPTANCE_WORLDS_V03):
        print(
            "warning: overrides on the v0.3 acceptance worlds 2000-2019; never tune on them "
            "(D-090)",
            file=sys.stderr,
        )
    with open(path, "a", encoding="utf-8") as handle:
        if workers == 1:
            results: Iterable[dict[str, Any]] = map(score_world, jobs)
            for row in results:
                handle.write(json.dumps(row) + "\n")
                handle.flush()
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(workers) as pool:
                for row in pool.imap_unordered(score_world, jobs):
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
    return len(jobs)


# --- summary ---------------------------------------------------------------------------


def seed_ranges(seeds: Iterable[int]) -> str:
    """Describe a set of integers as comma-separated ranges, e.g. ``0-99, 1000-1019``.

    Parameters
    ----------
    seeds : iterable of int
        The integers.

    Returns
    -------
    str
        The ranges in increasing order.
    """
    parts: list[str] = []
    ordered = sorted(set(seeds))
    first = previous = ordered[0]
    for value in [*ordered[1:], None]:
        if value is not None and value == previous + 1:
            previous = value
            continue
        parts.append(str(first) if first == previous else f"{first}-{previous}")
        if value is not None:
            first = previous = value
    return ", ".join(parts)


def _median(values: Iterable[float]) -> float:
    """Return the median of the values that are not NaN (refused fits), or NaN if none is."""
    finite = [value for value in values if not math.isnan(value)]
    return statistics.median(finite) if finite else math.nan


def _hc_share(row: dict[str, Any]) -> float:
    """Return ``shares["vehicle_model"] + shares["postcode"]`` of a line with shares."""
    shares = row["shares"]
    return float(shares["vehicle_model"] + shares["postcode"])


def has_hc(row: dict[str, Any]) -> bool:
    """Whether the summary shows the shares of a line: level 3, or hc components by overrides.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    bool
        False for lines without ``shares`` (written before v0.3) and for
        levels 0-2 without hc components, whose summary is that of v0.2.
    """
    return "shares" in row and (row["level"] >= 3 or _hc_share(row) > 0.0)


def _quantities(row: dict[str, Any]) -> dict[str, float]:
    """Return the ceilings of a world, the quantities of the ceiling criteria and the Scores.

    With hc components (`has_hc`) the five shares and their hc sum come after the ceilings.
    """
    linear, additive = row["linear_ceiling"], row["additive_ceiling"]
    values = {
        "linear ceiling": linear,
        "additive ceiling": additive,
        "additive - linear": additive - linear,
        "1 - additive": 1.0 - additive,
    }
    if has_hc(row):
        values.update({f"share {name}": value for name, value in row["shares"].items()})
        values["share vehicle_model + postcode"] = _hc_share(row)
    values.update({f"Score {name}": row[name] for name in row["models"]})
    return values


def _count(rows: list[dict[str, Any]], name: str, threshold: float) -> int:
    """Return in how many worlds the quantity `name` of `_quantities` is at least `threshold`."""
    return sum(_quantities(row)[name] >= threshold for row in rows)


def criteria_lines(level: int, rows: list[dict[str, Any]]) -> list[str]:
    """Return the spec §9 criteria of `level` with the number of worlds that meet them.

    Parameters
    ----------
    level : int
        Level of the rows.
    rows : list of dict
        Output lines of ``run``, one per world.

    Returns
    -------
    list of str
        Markdown list items; none for levels without criteria.
    """
    n = len(rows)
    lines: list[str] = []
    if level == 0:
        shortfall = max(1.0 - row["linear_ceiling"] for row in rows)
        lines.append(
            f"- linear ceiling >= 1 - 1e-6 in {_count(rows, 'linear ceiling', MIN_LINEAR_CEILING)}"
            f" of {n} worlds (largest 1 - linear ceiling {shortfall:.2g})"
        )
        if "PoissonGLM" in rows[0]["models"]:
            glm_ok = _count(rows, "Score PoissonGLM", MIN_GLM_SCORE)
            lines.append(f"- PoissonGLM Score >= {MIN_GLM_SCORE} in {glm_ok} of {n} worlds")
        p_values = [row["wald_p"] for row in rows if "wald_p" in row]
        if p_values:
            lines.append(
                f"- smallest Wald p-value {min(p_values):.4g} (criterion >= {MIN_WALD_P}); "
                f"below {MIN_WALD_P} in {sum(p < MIN_WALD_P for p in p_values)} worlds"
            )
    elif level == 1:
        additive_ok = _count(rows, "additive ceiling", MIN_ADDITIVE_CEILING)
        margin_ok = _count(rows, "additive - linear", MIN_STRUCTURE_MARGIN)
        both = sum(
            row["additive_ceiling"] >= MIN_ADDITIVE_CEILING
            and row["additive_ceiling"] - row["linear_ceiling"] >= MIN_STRUCTURE_MARGIN
            for row in rows
        )
        lines.append(f"- additive ceiling >= {MIN_ADDITIVE_CEILING} in {additive_ok} of {n} worlds")
        lines.append(f"- additive - linear >= {MIN_STRUCTURE_MARGIN} in {margin_ok} of {n} worlds")
        lines.append(f"- both in {both} of {n} worlds")
    elif level == 2:
        margin_ok = _count(rows, "1 - additive", MIN_STRUCTURE_MARGIN)
        lines.append(f"- 1 - additive >= {MIN_STRUCTURE_MARGIN} in {margin_ok} of {n} worlds")
    elif level == 3:
        lines.extend(level3_lines(rows))
    elif level == 4:
        lines.extend(level4_lines(rows))
    return lines


def _warned(row: dict[str, Any], name: str) -> bool:
    """Whether the fit of model `name` raised a warning in a world."""
    return bool(row.get(f"{name}_warnings", 0))


def comparison_line(label: str, rows: list[dict[str, Any]], better: str, other: str) -> str:
    """Return in how many worlds `better` scores higher than `other`, with the gap statistics.

    Parameters
    ----------
    label : str
        Start of the line, e.g. ``"L3.1"``.
    rows : list of dict
        Output lines of ``run`` that fitted both models.
    better, other : str
        Row names of the two models.

    Returns
    -------
    str
        A Markdown list item: the worlds with a higher Score of `better`
        (a refused fit of either model counts as not higher), the median,
        smallest and sd of the gap ``Score(better) - Score(other)`` over the
        worlds where both fits succeeded, then the refused and the warned
        fits of each model, counted separately.
    """
    n = len(rows)
    gaps = [row[better] - row[other] for row in rows]
    finite = [gap for gap in gaps if not math.isnan(gap)]
    wins = sum(gap > 0.0 for gap in finite)
    text = f"- {label}: {better} > {other} in {wins} of {n} worlds"
    if finite:
        smallest = min(finite)
        sd = f"{statistics.stdev(finite):.4f}" if len(finite) > 1 else "n/a"
        text += (
            f"; gap {better} - {other}: median {statistics.median(finite):+.4f}, "
            f"smallest {smallest:+.4f}, sd {sd}"
        )
    refused = [name for name in (better, other) if any(math.isnan(row[name]) for row in rows)]
    notes = [f"{name} refused in {sum(math.isnan(row[name]) for row in rows)}" for name in refused]
    notes += [
        f"{name} warned in {sum(_warned(row, name) for row in rows)}"
        for name in (better, other)
        if any(_warned(row, name) for row in rows)
    ]
    if notes:
        text += f" ({', '.join(notes)} of {n} worlds)"
    return text


def level3_lines(rows: list[dict[str, Any]]) -> list[str]:
    """Return the level-3 criteria of spec §12.12 and the tuning rule of §12.7, for reading.

    Parameters
    ----------
    rows : list of dict
        Output lines of ``run`` at level 3, one per world, all with the same models.

    Returns
    -------
    list of str
        Markdown list items: L3.1 and L3.2 (`comparison_line`, when the
        models were fitted), L3.3 with the tuning rule's share conditions,
        the spatial against the independent postcode prior (a result), and
        the hc labels with training claims.
    """
    n = len(rows)
    fitted = set(rows[0]["models"])
    criterion = f"criterion: at least {L3_MIN_WINS} of the {L3_WORLDS} acceptance worlds"
    lines: list[str] = []
    if {"PoissonGLMM", "PoissonGLM"} <= fitted:
        lines.append(comparison_line("L3.1", rows, "PoissonGLMM", "PoissonGLM") + f"; {criterion}")
    if {"PoissonGLMM", NOHC} <= fitted:
        lines.append(
            comparison_line("L3.2", rows, "PoissonGLMM", NOHC)
            + f"; {criterion} (tuning, spec §12.7 step 2: positive in all, smallest >= "
            f"{TUNING_MIN_L32_GAP})"
        )
    if all("shares" in row for row in rows):
        sums = [_hc_share(row) for row in rows]
        smallest = min(rows, key=_hc_share)
        medians = {
            name: statistics.median(row["shares"][name] for row in rows) for name in HC_COLUMNS
        }
        lines.append(
            f"- L3.3: share vehicle_model + postcode >= {MIN_HC_SHARE} in "
            f"{sum(value >= MIN_HC_SHARE for value in sums)} of {n} worlds; smallest "
            f"{min(sums):.4f} (dgp_seed {smallest['dgp_seed']}); tuning, spec §12.7 step 1: "
            f"(a) smallest >= {TUNING_MIN_HC_SHARE} "
            f"{'holds' if min(sums) >= TUNING_MIN_HC_SHARE else 'FAILS'}, (b) medians "
            + ", ".join(f"{name} {value:.4f}" for name, value in medians.items())
            + f" >= {TUNING_MIN_MEDIAN_SHARE} "
            + ("hold" if min(medians.values()) >= TUNING_MIN_MEDIAN_SHARE else "FAIL")
        )
    if {"PoissonGLMM", IID} <= fitted:
        lines.append(comparison_line("spatial against iid (a result)", rows, "PoissonGLMM", IID))
    with_hc = [row["hc"] for row in rows if "hc" in row]
    for column, key in (("vehicle_model", "vehicle_models"), ("postcode", "postcodes")):
        counts = [stats[f"train_{key}_with_claims"] for stats in with_hc]
        totals = [stats[f"{key}_with_policies"] for stats in with_hc]
        if counts and None not in counts:
            lines.append(
                f"- {column} labels with training claims: median "
                f"{statistics.median(counts):.0f} [{min(counts)}, {max(counts)}] of "
                f"{max(totals)} with policies"
            )
    return lines


def number_cell(values: Iterable[float]) -> str:
    """Return the median of the finite values, ``n/a`` if none.

    Four decimals; a median of absolute value 1e6 or more (the flat GLM on a few
    hundred claims) with three significant digits.

    Examples
    --------
    >>> number_cell([0.5, float("nan"), 0.25]), number_cell([float("nan")]), number_cell([-3e9])
    ('0.3750', 'n/a', '-3e+09')
    """
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return "n/a"
    median = statistics.median(finite)
    return f"{median:.4f}" if abs(median) < 1e6 else f"{median:.3g}"


def _smallest_at(rows: Sequence[Mapping[str, Any]], values: Sequence[float]) -> str:
    """Return the smallest of `values` (NaN first) with the ``dgp_seed`` of its row."""
    index = min(range(len(values)), key=lambda i: -math.inf if math.isnan(values[i]) else values[i])
    value = values[index]
    text = f"{value:+.4f}" if not abs(value) >= 1e6 else f"{value:+.3g}"
    return f"{text} (dgp_seed {rows[index]['dgp_seed']})"


def level4_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the three-Score table of level 4: one Markdown row per model key.

    Parameters
    ----------
    rows : sequence of mapping
        Level-4 output lines with fits, one per world.

    Returns
    -------
    list of str
        Per model, medians over worlds of the clean→clean, observed→observed
        and observed→clean Scores, of the drop clean→clean minus
        observed→observed and of its training side (clean→clean minus
        observed→clean) and prediction side (observed→clean minus
        observed→observed), the worlds with Score(observed) < Score(clean),
        and the median observed Score out of time.
    """
    lines = [
        "| model | clean→clean | observed→observed | observed→clean | drop | training side | "
        "prediction side | observed < clean | out of time (observed) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in rows[0]["level4"]["models"]:
        entries = [row["level4"]["models"][key] for row in rows]
        clean = [entry["clean"]["score"] for entry in entries]
        observed = [entry["observed"]["score"] for entry in entries]
        to_clean = [entry["observed"]["observed_to_clean"] for entry in entries]
        lower = sum(o < c for o, c in zip(observed, clean, strict=True))
        oot = [entry["out_of_time"]["score"] for entry in entries if "out_of_time" in entry]
        cells = [
            number_cell(clean),
            number_cell(observed),
            number_cell(to_clean),
            number_cell(c - o for c, o in zip(clean, observed, strict=True)),
            number_cell(c - t for c, t in zip(clean, to_clean, strict=True)),
            number_cell(t - o for t, o in zip(to_clean, observed, strict=True)),
            f"{lower} of {len(rows)}",
            number_cell(oot) if oot else "",
        ]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return lines


def l41_failures(row: Mapping[str, Any]) -> list[str]:
    """Return the L4.1 failures of a level-4 line: fits that raised or predicted badly.

    Parameters
    ----------
    row : mapping
        A level-4 output line with fits.

    Returns
    -------
    list of str
        ``"<model>, <split>: <reason>"`` for every model of `L41_MODELS` in the
        line whose fit, prediction or evaluation on an observed split raised,
        or whose prediction is not finite and > 0 everywhere (spec §13.12).
    """
    failures = []
    for key, entry in row["level4"]["models"].items():
        if key not in L41_MODELS:
            continue
        for split, part in (("random", "observed"), ("out_of_time", "out_of_time")):
            fit = entry.get(part)
            if fit is None:
                continue
            if "error" in fit:
                failures.append(f"{key}, {split}: {fit['error']}")
            elif not fit["prediction_ok"]:
                failures.append(f"{key}, {split}: a prediction is not finite and > 0")
    return failures


def unexpected_warnings(key: str, fit: Mapping[str, Any]) -> list[str]:
    """Return the warnings of a fit other than the expected D-045 warnings of a flat GLM or GAM.

    Parameters
    ----------
    key : str
        The model key of the fit.
    fit : mapping
        A `fit_and_score` entry.

    Returns
    -------
    list of str
        Its warning texts, without the D-045 warnings (`warning_kind`) when
        `key` is the flat `PoissonGLM` or `PoissonGAM` (spec §13.12, L4.1).
    """
    expected = key in L42_REPORTED
    return [text for text in fit["warnings"] if not (expected and warning_kind(text) == "D-045")]


def level4_lines(rows: list[dict[str, Any]]) -> list[str]:
    """Return the level-4 table and criteria of spec §13.12, for reading.

    Parameters
    ----------
    rows : list of dict
        Output lines of ``run`` at level 4, one per world, all with the same models.

    Returns
    -------
    list of str
        The three-Score table (`level4_table`, when models were fitted), then
        Markdown list items: L4.1 (`l41_failures`, and the warnings other
        than the expected D-045 ones), L4.2 for each of `L42_MODELS` and the
        reported flat GLM and GAM, L4.3 (a)-(d), the `Oracle` check and the
        realised defect statistics. The acceptance criteria (at least 18 of
        the 20 worlds 3000-3019 for L4.2, every world for L4.1 and L4.3) are
        quoted; ``tests/test_acceptance_v04.py`` is the check.
    """
    n = len(rows)
    lines: list[str] = []
    fitted = [row for row in rows if row["level4"]["models"]]
    if fitted:
        lines.extend(level4_table(fitted))
        lines.append("")
        keys = list(fitted[0]["level4"]["models"])
        ok = sum(not l41_failures(row) for row in fitted)
        failures = [
            f"{text} (dgp_seed {row['dgp_seed']})" for row in fitted for text in l41_failures(row)
        ]
        l41 = [key for key in keys if key in L41_MODELS]
        lines.append(
            f"- L4.1: every fit of {', '.join(l41)} on both observed splits gave finite positive "
            f"predictions in {ok} of {len(fitted)} worlds (criterion: every world)"
            + (f"; failures: {'; '.join(failures[:10])}" if failures else "")
        )
        to_clean_errors = [
            f"{key}: {row['level4']['models'][key]['observed']['observed_to_clean_error']} "
            f"(dgp_seed {row['dgp_seed']})"
            for row in fitted
            for key in keys
            if "observed_to_clean_error" in row["level4"]["models"][key]["observed"]
        ]
        if to_clean_errors:
            lines.append(
                "- observed→clean (reported, no criterion): predicting the clean test part "
                f"failed {len(to_clean_errors)} times; {'; '.join(to_clean_errors[:10])}"
            )
        for key in keys:
            warned = [
                (row["dgp_seed"], text)
                for row in fitted
                for part in ("observed", "out_of_time")
                if part in row["level4"]["models"][key]
                for text in unexpected_warnings(key, row["level4"]["models"][key][part])
            ]
            if warned:
                worlds = len({dgp for dgp, _ in warned})
                lines.append(
                    f"- warnings of {key} on the observed data (other than the expected D-045 "
                    f"warnings of the flat GLM and GAM) in {worlds} of {len(fitted)} worlds; "
                    f"first (dgp_seed {warned[0][0]}): {warned[0][1]}; none may come from the "
                    "defect rules (D-141)"
                )
        criterion = f"criterion: at least {L4_MIN_WINS} of the {L4_WORLDS} acceptance worlds"
        for key in keys:
            if key not in L42_MODELS and key not in L42_REPORTED:
                continue
            entries = [row["level4"]["models"][key] for row in fitted]
            drops = [e["clean"]["score"] - e["observed"]["score"] for e in entries]
            lower = sum(drop > 0.0 for drop in drops if not math.isnan(drop))
            refused = sum(math.isnan(drop) for drop in drops)
            label = "L4.2" if key in L42_MODELS else "reported (no criterion)"
            lines.append(
                f"- {label}: {key} Score(observed) < Score(clean) in {lower} of {len(fitted)} "
                f"worlds; drop median {number_cell(drops)}, smallest {_smallest_at(fitted, drops)}"
                + (f"; refused in {refused}" if refused else "")
                + (f"; {criterion}" if key in L42_MODELS else "")
            )
    sums = [_hc_share(row) for row in rows]
    margins = [1.0 - row["additive_ceiling"] for row in rows]
    frozen = [row["level4"]["frozen_oracle"]["margin"] for row in rows]
    tails = sum(row["level4"]["tail_threshold"] is not None for row in rows)
    lines.extend(
        [
            f"- L4.3 (a): share vehicle_model + postcode >= {MIN_L43_HC_SHARE} in "
            f"{sum(value >= MIN_L43_HC_SHARE for value in sums)} of {n} worlds; smallest "
            f"{_smallest_at(rows, sums)}",
            f"- L4.3 (b): 1 - additive ceiling >= {MIN_L43_STRUCTURE} in "
            f"{sum(value >= MIN_L43_STRUCTURE for value in margins)} of {n} worlds; smallest "
            f"{_smallest_at(rows, margins)}",
            f"- L4.3 (c): frozen-time oracle Score(random) - Score(out_of_time) > 0 in "
            f"{sum(value > 0.0 for value in frozen)} of {n} worlds; median {number_cell(frozen)}, "
            f"smallest {_smallest_at(rows, frozen)}",
            f"- L4.3 (d): the severity tail is on in {tails} of {n} worlds",
            f"- Oracle Score exactly 1 for every target on both observed splits in "
            f"{sum(row['level4']['oracle_ok'] for row in rows)} of {n} worlds",
        ]
    )
    names = list(dict.fromkeys(name for row in rows for name in row["level4"]["defect_shares"]))
    for name in names:
        shares = [row["level4"]["defect_shares"][name] for row in rows]
        realised = [share["realised"] for share in shares]
        relative = [share["relative"] for share in shares]
        expected = {share["expected"] for share in shares}
        lines.append(
            f"- realised {name} share (spec §13.10 step 1): median "
            f"{statistics.median(realised):.5f} [{min(realised):.5f}, {max(realised):.5f}], rate "
            + ("varies" if len(expected) > 1 else f"{expected.pop():g}")
            + f"; relative deviation [{min(relative):+.2%}, {max(relative):+.2%}]"
        )
    observed = [row["level4"]["observed"] for row in rows if row["level4"]["observed"]]
    if observed:
        recorded = [block["recorded_frequency"] for block in observed]
        clean = [row["observed_frequency"] for row in rows if row["level4"]["observed"]]
        copies = [block["n_copies"] for block in observed]
        lines.append(
            f"- records: median {statistics.median(copies):,.0f} copies; recorded frequency "
            f"(ΣN / Σ recorded e over the records) median {statistics.median(recorded):.4f} "
            f"against the clean ΣN / Σe {statistics.median(clean):.4f}"
        )
    return lines


def fit_notes(rows: list[dict[str, Any]]) -> list[str]:
    """Return the refused fits and the fits that warned, per frequency model.

    Parameters
    ----------
    rows : list of dict
        Output lines of ``run``, one per world, all with the same models.

    Returns
    -------
    list of str
        One Markdown list item per model with a refused or a warned fit: the
        number of worlds and the first message; none for lines without them
        (all lines written before v0.3).
    """
    lines: list[str] = []
    for name in rows[0]["models"]:
        refused = [row for row in rows if f"{name}_error" in row]
        if refused:
            lines.append(
                f"- {name}: refused (Score NaN) in {len(refused)} of {len(rows)} worlds; "
                f"first: {refused[0][f'{name}_error'][:MAX_WARNING_CHARS]}"
            )
        warned = [row for row in rows if _warned(row, name)]
        if warned:
            lines.append(
                f"- {name}: warnings in {len(warned)} of {len(rows)} worlds; first: "
                f"{warned[0][f'{name}_warning_texts'][0]}"
            )
        unconverged = sum(row.get(f"{name}_converged") is False for row in rows)
        if unconverged:
            lines.append(f"- {name}: not converged in {unconverged} of {len(rows)} worlds")
    return lines


def ranking_line(rows: list[dict[str, Any]], target: str = "frequency") -> str | None:
    """Return the ranking of the fitted competitors, or None if fewer than two are fitted.

    Parameters
    ----------
    rows : list of dict
        Output lines of ``run``, one per world, all with the same models.
    target : str, default "frequency"
        Whose competitors to rank: `COMPETITORS` for the frequency,
        `TARGET_COMPETITORS` otherwise.

    Returns
    -------
    str or None
        A Markdown list item: in how many worlds each competitor has the
        highest Score (ties count for none), and the difference between the
        best and the second-best median Score.
    """
    candidates = COMPETITORS if target == "frequency" else TARGET_COMPETITORS[target]
    fitted = target_models(rows[0], target)
    competitors = [name for name in candidates if name in fitted]
    if len(competitors) < 2:
        return None
    keys = {name: score_key(target, name) for name in competitors}
    best = dict.fromkeys(competitors, 0)
    for row in rows:
        # A refused fit (NaN) ranks below every Score.
        values = {
            name: -math.inf if math.isnan(row[keys[name]]) else row[keys[name]]
            for name in competitors
        }
        top = max(competitors, key=values.__getitem__)
        if all(values[top] > values[name] for name in competitors if name != top):
            best[top] += 1
    medians = sorted(
        (
            (median, name)
            for name in competitors
            if not math.isnan(median := _median(row[keys[name]] for row in rows))
        ),
        reverse=True,
    )
    counts = ", ".join(f"{name} {best[name]}" for name in competitors)
    text = f"- highest Score (a result, not a criterion): {counts} of {len(rows)} worlds"
    if len(medians) < 2:  # a model refused in every world has no median
        return text
    (first, leader), (second, runner_up) = medians[:2]
    return f"{text}; median of {leader} minus median of {runner_up}: {first - second:+.4f}"


def target_lines(level: int, target: str, rows: list[dict[str, Any]]) -> list[str]:
    """Return the Markdown table of the Scores of the severity or the pure premium.

    Parameters
    ----------
    level : int
        Level of the rows.
    target : str
        ``"severity"`` or ``"pure_premium"``.
    rows : list of dict
        Output lines of ``run``, one per world, all with the same models.

    Returns
    -------
    list of str
        A heading, a table of median, minimum and maximum Score and the
        median seconds of each model (for a product, those of its two
        factors), then, for the severity at level 0, the Wald criterion of
        spec §10.10, and the ranking of the competitors.
    """
    names = target_models(rows[0], target)
    lines = [
        "",
        f"#### {TARGET_TITLES[target]}",
        "",
        "| model | median | min | max | median seconds |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        key = score_key(target, name)
        values = [row[key] for row in rows]
        seconds = statistics.median(row[f"{key}_s"] for row in rows)
        lines.append(
            f"| {name} | {statistics.median(values):.4f} | {min(values):.4f} | "
            f"{max(values):.4f} | {seconds:.1f} |"
        )
    notes: list[str] = []
    tested = [row for row in rows if "severity/wald_p" in row]
    if target == "severity" and tested:
        smallest = min(tested, key=lambda row: row["severity/wald_p"])
        below = sum(row["severity/wald_p"] < MIN_SEVERITY_WALD_P for row in tested)
        criterion = (
            f"criterion >= {MIN_SEVERITY_WALD_P} at level 0" if level == 0 else "no criterion"
        )
        notes.append(
            f"- smallest severity Wald p-value {smallest['severity/wald_p']:.4g} "
            f"(dgp_seed {smallest['dgp_seed']}; {criterion}); below {MIN_SEVERITY_WALD_P} in "
            f"{below} of {len(tested)} worlds"
        )
    ranking = ranking_line(rows, target)
    if ranking is not None:
        notes.append(ranking)
    return [*lines, "", *notes] if notes else lines


def summarize_group(
    level: int,
    sampling: str,
    overrides: str,
    models: tuple[str, ...],
    rows: list[dict[str, Any]],
    targets: tuple[str, ...] = DEFAULT_TARGETS,
) -> str:
    """Format the summary of one level, sample seeds, overrides, models and targets as Markdown.

    Parameters
    ----------
    level : int
        Level of the rows.
    sampling : str
        How the sample seeds were chosen (see `sampling_key`).
    overrides : str
        Canonical JSON text of the overrides of the rows.
    models : tuple of str
        Frequency models fitted in the rows.
    rows : list of dict
        Output lines of ``run``, one per world.
    targets : tuple of str, default ("frequency",)
        Targets of the rows, in canonical order.

    Returns
    -------
    str
        A heading, a table of median, minimum and maximum of the ceilings and
        of the frequency Scores, the criteria of the level and the ranking of
        the competitors; then a table per further target (`target_lines`).
        For the frequency alone, the text is that of the script before
        ``--targets``.
    """
    rows = sorted(rows, key=lambda row: row["dgp_seed"])
    n = len(rows)
    extra = [target for target in targets if target != "frequency"]
    if "frequency" in targets:
        described = ", ".join(models) if models else "none (ceilings only)"
    else:
        described = "none (the frequency is not a target)"
    lines = [
        f"### Level {level}, {sampling}, overrides {overrides}"
        + ("" if models or extra else ", ceilings only")
        + (f", targets {', '.join(targets)}" if extra else ""),
        "",
        f"{n} worlds, dgp_seed {seed_ranges(row['dgp_seed'] for row in rows)}; "
        f"{'frequency models' if extra else 'models'}: {described}. "
        "Ceilings and Scores on the test part.",
        "",
        "| quantity | median | min | max |",
        "| --- | ---: | ---: | ---: |",
    ]
    table = [_quantities(row) for row in rows]
    for name in table[0]:
        values = [values[name] for values in table if not math.isnan(values[name])]
        if not values:  # every fit refused
            lines.append(f"| {name} | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| {name} | {statistics.median(values):.4f} | {min(values):.4f} | {max(values):.4f} |"
        )
    lines.append("")
    lines.extend(criteria_lines(level, rows))
    ranking = ranking_line(rows)
    if ranking is not None:
        lines.append(ranking)
    lines.extend(fit_notes(rows))
    if extra:
        seconds = [row["total_s"] for row in rows]
    else:
        seconds = [
            row["make_task_s"] + row["ceilings_s"] + sum(row[f"{name}_s"] for name in models)
            for row in rows
        ]
    lines.append(f"- median seconds per world {statistics.median(seconds):.1f}")
    for target in extra:
        lines.extend(target_lines(level, target, rows))
    return "\n".join(lines)


def summary(path: str) -> str:
    """Summarize an output file of ``run`` by level, sample seeds, overrides, models and targets.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    str
        Markdown, one section per (level, sample seeds, overrides, models,
        targets).
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in read_rows(path):
        level, _, *rest, _ = resume_key(row)  # the knobs: see mixed_knobs_note
        groups[(level, *rest)].append(row)
    return "\n\n".join(
        summarize_group(
            groups[key][0]["level"],
            groups[key][0]["sampling"],
            groups[key][0]["overrides"],
            tuple(groups[key][0]["models"]),
            groups[key],
            row_targets(groups[key][0]),
        )
        + mixed_knobs_note(groups[key])
        for key in sorted(groups)
    )


def mixed_knobs_note(rows: list[dict[str, Any]]) -> str:
    """Return a warning line if the lines of a group hold more than one set of resolved knobs.

    Lines written before v0.3 have no knobs and are not counted, so the summary
    of an older file is unchanged.
    """
    presets = {json.dumps(row["knobs"], sort_keys=True) for row in rows if "knobs" in row}
    if len(presets) <= 1:
        return ""
    return (
        f"\n- **mixed knobs**: {len(presets)} sets of resolved knobs in this group (a preset "
        "changed between runs); write the new run into a new file"
    )


# --- command line ----------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name; by default ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        The parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="score worlds and append them to a file")
    run_parser.add_argument("path", help="output file, JSON lines")
    run_parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="levels to run (default: 0 1 2; level 3 adds PoissonGLMM and its comparisons; "
        "level 4 fits each model on the observed data and on the twin, all targets by default)",
    )
    run_parser.add_argument("--first", type=int, default=0, help="first dgp_seed")
    run_parser.add_argument("--last", type=int, default=19, help="last dgp_seed, inclusive")
    run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="sample seed of every world (default: seed = dgp_seed)",
    )
    run_parser.add_argument(
        "--overrides",
        type=json.loads,
        default=None,
        help="knob overrides as JSON, e.g. '{\"signal_strength\": 0.45}'",
    )
    run_parser.add_argument(
        "--override",
        type=parse_override,
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="one knob override, repeatable; VALUE as JSON, else a string "
        "(e.g. severity_family=lognormal); merged with --overrides",
    )
    run_parser.add_argument(
        "--ceilings-only", action="store_true", help="compute the ceilings, fit no model"
    )
    run_parser.add_argument(
        "--targets",
        nargs="+",
        choices=TARGETS,
        default=None,
        help="targets to score (default: frequency, at level 4 all three); severity and "
        "pure_premium add their models",
    )
    run_parser.add_argument("--workers", type=int, default=1, help="worker processes")
    summary_parser = commands.add_parser("summary", help="print the Markdown summary of a file")
    summary_parser.add_argument("path", help="output file of run")
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        if args.last < args.first:
            parser.error("--last must not be smaller than --first")
        if args.seed is not None and args.seed < 0:
            parser.error("--seed must not be negative")
        if args.overrides is not None and not isinstance(args.overrides, dict):
            parser.error("--overrides must be a JSON object")
        if args.override:
            try:
                args.overrides = merge_overrides(args.overrides, args.override)
            except ValueError as error:
                parser.error(str(error))
        if args.ceilings_only and args.targets not in (None, ["frequency"]):
            parser.error("--ceilings-only fits no model; it cannot be combined with --targets")
        if args.targets is not None:  # otherwise the level's default (level_targets)
            args.targets = canonical_targets(args.targets)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments; by default ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status: 0, or 2 if the run is refused (`check_sample_seed`,
        `check_protocol_v04`).
    """
    args = parse_args(argv)
    if args.command == "run":
        try:
            if args.override:
                check_override_worlds(range(args.first, args.last + 1))
            count = run(
                args.path,
                args.levels,
                range(args.first, args.last + 1),
                args.overrides or None,
                args.workers,
                seed=args.seed,
                models=() if args.ceilings_only else None,
                targets=args.targets,
            )
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"scored {count} worlds into {args.path}")
    else:
        print(summary(args.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
