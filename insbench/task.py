"""Tasks and the datasets handed to models (spec §3, §6 and §10.5).

A `Task` is one generated benchmark problem: a world (chosen by ``dgp_seed``
and the knobs), a portfolio of policies drawn in it (chosen by ``seed``), the
observed claim counts and claim amounts and, kept apart, the true claim
frequency, mean claim amount (severity) and pure premium of every policy.
`make_task` builds one.

A `Dataset` is what a model sees: the policies of a task, or of one part of
its split, with their features, exposure, observed claim counts and
individual claims. It never holds the truth (invariant 4): the truth stays
with the task, is looked up by ``policy_id`` when predictions are evaluated,
and is handed out only by `Task.truth`.

A task with a positive defect knob (``missing_rate``, ``error_rate``,
``duplicate_rate``, ``exposure_error_rate``; spec §13) hands out **observed
records**: the features with missing values and input errors, the recorded
exposure and zero-claim copies of some policies, built by
`insbench.corruption.observe` from the clean portfolio. The task keeps the
clean portfolio, and the truth, the evaluation and the ceilings use it;
`Task.clean_data` returns the clean data of the policies of a dataset (spec
§13.8).
"""

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from insbench import metrics
from insbench._numpy import check_numpy
from insbench.card import Card
from insbench.ceilings import Ceilings, class_ceilings
from insbench.claims import sample_claim_amounts, sample_claim_counts, sample_frailty
from insbench.config import (
    COPY_ID_OFFSET,
    LEVELS,
    Knobs,
    check_copy_ids,
    check_n_policies,
    resolve_knobs,
)
from insbench.corruption import (
    DENSITY_DIVISOR,
    ERROR_DEFAULTS,
    ERROR_FORMS,
    ERROR_SENTINELS,
    EXPOSURE_FORMS,
    MAX_RECORDED_DAYS,
    Observed,
    ObservedStatistics,
    error_columns,
    has_defects,
    observe,
    record_layout,
)
from insbench.missingness import (
    _MAR_TERMS,
    ANCHORS,
    MAR_REGION_ORDER,
    MNAR_WEIGHT,
    missing_blocks,
    missing_dtypes,
)
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    feature_dag,
    sample_exposure,
    sample_features,
    sample_noise_features,
)
from insbench.rng import KeyedSeed, check_seed, sample_stream
from insbench.timeline import (
    N_START_DAYS,
    ORIGIN,
    YEAR_DAYS,
    as_day_dates,
    dates_from_days,
    days_at_risk,
    inflate_amounts,
    n_test_policies,
    out_of_time_split,
    sample_claim_timing,
    sample_start_days,
    years,
)
from insbench.world import World, build_world

__all__ = ["Dataset", "Task", "make_task"]

FloatArray = npt.NDArray[np.float64]

SPLIT_KINDS: Final[tuple[str, ...]] = ("random", "out_of_time")
"""Split kinds available in this version."""

# Split kinds of later versions, by the version that brings them (none at the moment).
_FUTURE_SPLIT_KINDS: Final[Mapping[str, str]] = {}

# pandas < 3 copies the blocks in concat unless told otherwise; pandas >= 3 never copies
# (copy-on-write) and deprecates the keyword. Under copy-on-write a shallow copy of a frame
# is also an independent (lazy) copy.
_PANDAS_HAS_COPY_ON_WRITE: Final[bool] = int(pd.__version__.partition(".")[0]) >= 3

# Names that X must not use: the other fields of a Dataset and the truth columns.
_RESERVED_COLUMNS: Final[tuple[str, ...]] = (
    "policy_id",
    "exposure",
    "claim_count",
    "lambda_true",
    "mu_true",
    "pp_true",
    "start_date",
)

CLAIM_COLUMNS: Final[tuple[str, ...]] = ("policy_id", "claim_id", "amount", "claim_date")
"""The columns of `Dataset.claims`, in their order; ``claim_date`` is optional (spec §12.9)."""

# The columns that every claims table has; claim_date may follow them.
_REQUIRED_CLAIM_COLUMNS: Final[tuple[str, ...]] = CLAIM_COLUMNS[:3]

# The start years of the calendar, 2021 ... 2025 (spec §12.9: calibration["achieved"]).
_START_YEARS: Final[tuple[int, ...]] = tuple(
    range(int(str(ORIGIN)[:4]), int(str(ORIGIN + np.timedelta64(N_START_DAYS - 1, "D"))[:4]) + 1)
)

# The unit of the dates in the frames: pandas holds no datetime64[D] (spec §12.9).
_FRAME_DATE_UNIT: Final[str] = "datetime64[s]"

# The columns of a policies table that are not features (Dataset.to_frame, Dataset.from_frame).
_FRAME_FIELDS: Final[frozenset[str]] = frozenset(
    {"policy_id", "exposure", "claim_count", "start_date"}
)

# The only text form of a start date that Dataset.from_frame parses (spec §14.10.2).
_ISO_DAY: Final[re.Pattern[str]] = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def unlabelled_error(subject: str) -> ValueError:
    """Return the error of a callable that needs claim counts, on an unlabelled dataset.

    Spec §14.10.2 (D-175): every ``fit``, ``Task.evaluate*``, ``Task.ceilings``
    and ``coefficient_recovery`` raise it, with `subject` the qualified name of
    the callable.

    Examples
    --------
    >>> from insbench.task import unlabelled_error
    >>> unlabelled_error("PoissonGLM.fit")
    ValueError('PoissonGLM.fit needs claim counts; this dataset has none (an unlabelled part)')
    """
    return ValueError(f"{subject} needs claim counts; this dataset has none (an unlabelled part)")


def claim_counts(data: "Dataset", subject: str) -> npt.NDArray[np.int64]:
    """Return the claim counts of a dataset, or raise `unlabelled_error` if it has none."""
    counts = data.claim_count
    if counts is None:
        raise unlabelled_error(subject)
    return counts


def _vector(name: str, values: object) -> npt.NDArray[Any]:
    """Return `values` as a one-dimensional numpy array without copying an array."""
    if isinstance(values, pd.Series | pd.Index):
        array: npt.NDArray[Any] = np.asarray(values.to_numpy())
    elif isinstance(values, np.ndarray):
        array = values
    elif isinstance(values, list | tuple):
        array = np.asarray(values)
    else:
        raise TypeError(
            f"{name} must be a one-dimensional numpy array, got {type(values).__name__}"
        )
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    return array


def _first_bad(name: str, array: npt.NDArray[Any], bad: npt.NDArray[np.bool_], rule: str) -> str:
    index = int(np.argmax(bad))
    count = int(np.count_nonzero(bad))
    return (
        f"{name} must be {rule}: {count:,} of {array.size:,} values are not "
        f"(first at index {index}: {array[index].item()!r})"
    )


def _integers(name: str, values: object) -> npt.NDArray[np.int64]:
    array = _vector(name, values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must be an array of integers, got dtype {array.dtype}")
    if array.dtype.kind == "u" and array.size and int(array.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} has values that do not fit into int64")
    return array.astype(np.int64, copy=False)


def _read_only(array: npt.NDArray[Any]) -> Any:
    """Return a read-only view; the caller's array keeps its own flags."""
    view = array.view()
    view.flags.writeable = False
    return view


def _repeats(name: str, array: npt.NDArray[Any], repeated: npt.NDArray[np.bool_]) -> str:
    first = int(np.argmax(repeated))
    return (
        f"{int(np.count_nonzero(repeated)):,} of the {array.size:,} values of {name} repeat an "
        f"earlier one (first at index {first}: {array[first].item()!r})"
    )


def _claim_integers(name: str, column: pd.Series, size: int) -> npt.NDArray[np.int64]:
    # An empty column has no values to check; built from an empty list it is float or object.
    if size == 0:
        return np.zeros(0, dtype=np.int64)
    return _integers(name, column)


def _claim_amounts(column: pd.Series, size: int) -> npt.NDArray[np.float64]:
    if size == 0:
        return np.zeros(0, dtype=np.float64)
    values = _vector("claims['amount']", column)
    if values.dtype.kind not in "iuf":
        raise TypeError(
            f"claims['amount'] must be an array of real numbers, got dtype {values.dtype}"
        )
    amount = values.astype(np.float64, copy=False)
    bad = ~(np.isfinite(amount) & (amount > 0.0))
    if bad.any():
        raise ValueError(
            _first_bad("claims['amount']", amount, bad, "finite and strictly positive")
        )
    return amount


def _claim_dates(column: pd.Series, size: int) -> npt.NDArray[np.datetime64]:
    """Validate the column ``claim_date`` and return it exactly as ``datetime64[D]``."""
    if size == 0:
        return np.zeros(0, dtype="datetime64[D]")
    return as_day_dates(column, "claims['claim_date']")


def _check_periods(
    claim_day: npt.NDArray[np.datetime64],
    positions: npt.NDArray[np.intp],
    number: npt.NDArray[np.int64],
    start_date: npt.NDArray[np.datetime64],
    exposure: npt.NDArray[np.float64],
) -> None:
    """Check that every claim lies in its policy's period (spec §12.9).

    The period of policy ``i`` is ``start_date[i]`` to ``start_date[i] + D_i - 1``
    with ``D_i = max(1, floor(365 * exposure[i] + 1/2))`` (`days_at_risk`); the
    offsets are exact integer differences of ``datetime64[D]`` values.
    """
    start = start_date[positions]
    offset = claim_day.view(np.int64) - start.view(np.int64)
    days = days_at_risk(exposure)[positions]
    outside = (offset < 0) | (offset > days - 1)
    if outside.any():
        first = int(np.argmax(outside))
        span = int(days[first]) - 1
        # An absurd exposure gives a period end that datetime64[D] cannot hold.
        last = start[first] + np.timedelta64(span, "D") if span <= 10**9 else f"+{span:,} days"
        raise ValueError(
            "every claim_date must lie in the period of its policy, from start_date to "
            "start_date + D - 1 days with D = max(1, floor(365 * exposure + 1/2)): "
            f"{int(np.count_nonzero(outside)):,} of the {claim_day.size:,} claims do not (first "
            f"at index {first}: claim_id {int(number[first])} on {claim_day[first]}, its policy "
            f"runs from {start[first]} to {last})"
        )


def _check_claims(
    claims: object,
    policy_id: npt.NDArray[np.int64],
    claim_count: npt.NDArray[np.int64],
    exposure: npt.NDArray[np.float64],
    start_date: npt.NDArray[np.datetime64] | None,
) -> pd.DataFrame:
    """Validate the claims of a dataset and return them as a new frame (spec §10.5, §12.9).

    Hash lookups and one ``bincount``: O(n + M) for n policies and M claims.
    `start_date` is the dataset's validated ``datetime64[D]`` array or ``None``.
    """
    if not isinstance(claims, pd.DataFrame):
        raise TypeError(f"claims must be a pandas DataFrame or None, got {type(claims).__name__}")
    names = set(claims.columns)
    dated = "claim_date" in names
    expected = CLAIM_COLUMNS if dated else _REQUIRED_CLAIM_COLUMNS
    if len(claims.columns) != len(expected) or names != set(expected):
        raise ValueError(
            "claims must have exactly the columns policy_id, claim_id and amount, and "
            f"optionally claim_date, got {[str(name) for name in claims.columns]}"
        )
    size = len(claims)
    owner = _claim_integers("claims['policy_id']", claims["policy_id"], size)
    number = _claim_integers("claims['claim_id']", claims["claim_id"], size)
    amount = _claim_amounts(claims["amount"], size)
    claim_day = _claim_dates(claims["claim_date"], size) if dated else None

    policies = pd.Index(policy_id)
    if not policies.is_unique:
        raise ValueError(
            "claims can be attached only to a dataset whose policy_id values are unique, but "
            f"{_repeats('policy_id', policy_id, np.asarray(policies.duplicated()))}; pass "
            "claims=None for a resample of policies (Task.evaluate_severity and "
            "Task.evaluate_pure_premium use the task's own claims)"
        )
    repeated = np.asarray(pd.Index(number).duplicated())
    if repeated.any():
        raise ValueError(
            f"claims['claim_id'] must be unique: {_repeats('claim_id', number, repeated)}"
        )
    positions = np.asarray(policies.get_indexer(owner), dtype=np.intp)
    unknown = positions < 0
    if unknown.any():
        first = int(np.argmax(unknown))
        raise ValueError(
            "every claim must belong to a policy of the dataset: "
            f"{int(np.count_nonzero(unknown)):,} of the {size:,} claims have a policy_id that "
            f"is not in the dataset's policy_id (first at index {first}: policy_id "
            f"{int(owner[first])})"
        )
    listed = np.bincount(positions, minlength=policy_id.size)
    differs = listed != claim_count
    if differs.any():
        first = int(np.argmax(differs))
        raise ValueError(
            "claims must have claim_count rows for every policy: "
            f"{int(np.count_nonzero(differs)):,} of the {policy_id.size:,} policies have another "
            f"number of rows (first at index {first}: policy_id {int(policy_id[first])} has "
            f"{int(listed[first])} rows and claim_count {int(claim_count[first])})"
        )
    columns: dict[str, npt.NDArray[Any]] = {
        "policy_id": owner,
        "claim_id": number,
        "amount": amount,
    }
    if claim_day is not None:
        if start_date is not None:
            _check_periods(claim_day, positions, number, start_date, exposure)
        columns["claim_date"] = claim_day.astype(_FRAME_DATE_UNIT)
    return pd.DataFrame(columns, copy=True)


@dataclass(frozen=True, eq=False, repr=False)
class Dataset:
    """Policies as a model sees them: features, exposure, claim counts and claims.

    `insbench.Task.split` returns two datasets, train and test. All fields
    describe the same policies in the same order: row ``i`` of `X` belongs to
    ``policy_id[i]``, ``exposure[i]``, ``claim_count[i]`` and
    ``start_date[i]``, and `claims` lists the individual claims of these
    policies. Predictions are matched to a dataset by position.

    A dataset without claim counts (``claim_count=None``, and then
    ``claims=None``) is *unlabelled*, as the published test part of a hidden
    suite task (spec §14.10.2): ``len``, `X`, `exposure`, `start_date`,
    `policy_id` and the ``predict`` of every baseline work on it, while every
    ``fit``, `insbench.Task.evaluate` and its two siblings,
    `insbench.Task.ceilings` and ``coefficient_recovery`` raise
    ``ValueError``. `from_frame` builds a dataset from a policies table.

    Parameters
    ----------
    policy_id : numpy.ndarray
        Policy identifiers, integers, shape ``(n,)``. Stored as int64.
    X : pandas.DataFrame
        Features only, one row per policy. The truth is never part of it: the
        columns ``policy_id``, ``exposure``, ``claim_count``, ``lambda_true``,
        ``mu_true``, ``pp_true`` and ``start_date`` are rejected. The index is
        not used.
    exposure : numpy.ndarray
        Time at risk in years, finite and strictly positive, shape ``(n,)``.
        Stored as float64.
    claim_count : numpy.ndarray or None
        Observed number of claims, non-negative integers, shape ``(n,)``.
        Stored as int64. ``None`` for an unlabelled dataset; it has no
        default and is passed, ``None`` included, in its position.
    claims : pandas.DataFrame or None, default None
        The individual claims of the policies, one row per claim, with exactly
        the columns ``policy_id`` and ``claim_id`` (integers) and ``amount``
        (real numbers, finite and strictly positive), and optionally
        ``claim_date`` (dates, with the rules of `start_date`), in any order.
        Every ``policy_id`` must be one of the dataset's, every policy must
        have exactly ``claim_count`` rows, and ``claim_id`` must be unique;
        an unlabelled dataset has no claims. When both ``claim_date`` and
        `start_date` are given, every claim must
        lie in its policy's period: ``0 <= claim_date - start_date <= D - 1``
        days, with ``D = max(1, floor(365 * exposure + 1/2))`` the days at
        risk. Claims can be attached only when `policy_id` has no duplicates:
        a resample that repeats a policy would repeat its claims and their
        ``claim_id``; pass ``None`` for it (the evaluation methods of
        `insbench.Task` use the task's own claims anyway). ``None`` means that
        no claims are given. The datasets of a task always carry their
        claims, with ``claim_date``.
    start_date : array-like of datetime64 or None, default None
        The first day at risk of every policy, shape ``(n,)``: a numpy array,
        pandas ``Series`` or ``Index`` of a time-zone-naive ``datetime64``
        dtype of any unit (a list or tuple goes through ``numpy.asarray``).
        Every value must be a whole day (midnight; the units ``W``, ``M`` and
        ``Y`` stand for their first day), not NaT, and representable in
        ``datetime64[s]``. The datasets of a task always carry it; a dataset
        built by hand may omit it. Dates are kept outside `X` (spec §12.9).

    Attributes
    ----------
    claims : pandas.DataFrame or None
        A copy of the claims passed in, with the columns ``policy_id``
        (int64), ``claim_id`` (int64), ``amount`` (float64) and, if given,
        ``claim_date`` (``datetime64[s]``, every value a midnight) in this
        order, the rows in the order given and a fresh ``RangeIndex``; or
        ``None``. The datasets of a task list the claims in the order of the
        dataset's policies and, within a policy, by ``claim_id``, the
        task-wide claim number (spec §10.5).
    start_date : numpy.ndarray or None
        The start dates as ``datetime64[D]``, converted exactly; or ``None``.

    Raises
    ------
    TypeError
        If a field has the wrong type: `X` or `claims` is not a DataFrame, an
        array is not numeric, `policy_id` or `claim_count` is not of an
        integer dtype (float counts usually mean that a rate was passed),
        `start_date` is not of a ``datetime64`` dtype with a unit and without
        a time zone, or a column of `claims` has the wrong dtype.
    ValueError
        If an array is not one-dimensional, the lengths differ, `X` has
        duplicate or reserved column names, an exposure is not finite and
        positive, a claim count is negative, or a start date is NaT, not a
        whole day or out of range; or if `claims` does not have exactly its
        three or four columns, has a repeated ``claim_id``, a claim of an
        unknown policy, a number of rows per policy other than its
        ``claim_count``, an amount that is not finite and positive, a claim
        date that breaks the rules of `start_date` or lies outside its
        policy's period, or is given while `policy_id` has duplicates or
        `claim_count` is ``None``.

    Notes
    -----
    The dataset is immutable: fields cannot be reassigned and the four arrays
    are read-only views (the arrays passed in keep their own flags, and no
    data is copied when they already have the stored dtype). `X` is kept as
    given; do not modify it, or `claims`, in place. The datasets that a task
    hands out (`insbench.Task.data`, `insbench.Task.split`) share no writable
    memory with the task, so changing them, `X` and `claims` included, never
    changes the task.

    Validating `claims` costs O(n + M) for n policies and M claims (hash
    lookups), about 0.01 s for 1,000,000 policies.

    ``len(dataset)`` is the number of policies. Two datasets are equal when
    all their fields hold the same values, `claims` and `start_date`
    included (a dataset with dates differs from the same one without, and
    an unlabelled one from the same one with counts); a dataset is not
    hashable.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench import Dataset
    >>> data = Dataset(
    ...     policy_id=np.array([1, 2, 3]),
    ...     X=pd.DataFrame({"driver_age": [23, 41, 67]}),
    ...     exposure=np.array([1.0, 0.5, 0.25]),
    ...     claim_count=np.array([0, 1, 0]),
    ... )
    >>> data
    Dataset(n_policies=3, n_features=1, total_exposure=1.75, n_claims=1)
    >>> len(data)
    3
    >>> round(float(data.claim_count.sum() / data.exposure.sum()), 4)  # claims per year
    0.5714

    With the claims of the policies (policy 2 has one claim):

    >>> claims = pd.DataFrame({"policy_id": [2], "claim_id": [1], "amount": [1250.0]})
    >>> with_claims = Dataset(
    ...     policy_id=np.array([1, 2, 3]),
    ...     X=pd.DataFrame({"driver_age": [23, 41, 67]}),
    ...     exposure=np.array([1.0, 0.5, 0.25]),
    ...     claim_count=np.array([0, 1, 0]),
    ...     claims=claims,
    ... )
    >>> with_claims.claims
       policy_id  claim_id  amount
    0          2         1  1250.0
    >>> with_claims.claims is claims  # a copy
    False

    With start dates and claim dates (the half-year policy 2 runs 183 days,
    from 2024-03-01 to 2024-08-30):

    >>> dated = Dataset(
    ...     policy_id=np.array([1, 2, 3]),
    ...     X=pd.DataFrame({"driver_age": [23, 41, 67]}),
    ...     exposure=np.array([1.0, 0.5, 0.25]),
    ...     claim_count=np.array([0, 1, 0]),
    ...     claims=claims.assign(claim_date=np.datetime64("2024-05-17")),
    ...     start_date=np.array(["2023-07-01", "2024-03-01", "2025-12-31"], "datetime64[D]"),
    ... )
    >>> dated.start_date
    array(['2023-07-01', '2024-03-01', '2025-12-31'], dtype='datetime64[D]')
    >>> dated.claims
       policy_id  claim_id  amount claim_date
    0          2         1  1250.0 2024-05-17

    Without claim counts (an unlabelled part):

    >>> unlabelled = Dataset(np.array([1, 2, 3]), data.X, data.exposure, None)
    >>> unlabelled
    Dataset(n_policies=3, n_features=1, total_exposure=1.75, claim_count=None)
    >>> unlabelled.claim_count is None, unlabelled.claims is None
    (True, True)
    """

    policy_id: npt.NDArray[np.int64]
    X: pd.DataFrame
    exposure: npt.NDArray[np.float64]
    claim_count: npt.NDArray[np.int64] | None
    claims: pd.DataFrame | None = None
    start_date: npt.NDArray[np.datetime64] | None = None

    def __post_init__(self) -> None:
        policy_id = _integers("policy_id", self.policy_id)
        n = policy_id.size

        if not isinstance(self.X, pd.DataFrame):
            raise TypeError(f"X must be a pandas DataFrame, got {type(self.X).__name__}")
        if len(self.X) != n:
            raise ValueError(f"X has {len(self.X):,} rows but policy_id has {n:,} entries")
        if not self.X.columns.is_unique:
            duplicated = [str(c) for c in self.X.columns[self.X.columns.duplicated()].unique()]
            raise ValueError(f"X has duplicate column names: {', '.join(duplicated)}")
        reserved = [name for name in _RESERVED_COLUMNS if name in self.X.columns]
        if reserved:
            raise ValueError(
                f"X must hold features only, but it has the columns {', '.join(reserved)}; "
                "the exposure, the claim counts and the truth are kept outside X"
            )

        exposure = _vector("exposure", self.exposure)
        if exposure.dtype.kind not in "iuf":
            raise TypeError(
                f"exposure must be an array of real numbers, got dtype {exposure.dtype}"
            )
        exposure = exposure.astype(np.float64, copy=False)
        if exposure.size != n:
            raise ValueError(
                f"exposure has length {exposure.size:,} but policy_id has {n:,} entries"
            )
        bad = ~(np.isfinite(exposure) & (exposure > 0.0))
        if bad.any():
            raise ValueError(_first_bad("exposure", exposure, bad, "finite and strictly positive"))

        claim_count = None
        if self.claim_count is not None:  # None: an unlabelled dataset (spec §14.10.2)
            claim_count = _integers("claim_count", self.claim_count)
            if claim_count.size != n:
                raise ValueError(
                    f"claim_count has length {claim_count.size:,} but policy_id has {n:,} entries"
                )
            negative = claim_count < 0
            if negative.any():
                raise ValueError(_first_bad("claim_count", claim_count, negative, "non-negative"))

        start_date = None
        if self.start_date is not None:
            start_date = as_day_dates(self.start_date, "start_date")
            if start_date.size != n:
                raise ValueError(
                    f"start_date has length {start_date.size:,} but policy_id has {n:,} entries"
                )

        claims = None
        if self.claims is not None:
            if claim_count is None:
                raise ValueError(
                    "claims must be None when claim_count is None (an unlabelled part has no "
                    "claims)"
                )
            claims = _check_claims(self.claims, policy_id, claim_count, exposure, start_date)

        object.__setattr__(self, "policy_id", _read_only(policy_id))
        object.__setattr__(self, "exposure", _read_only(exposure))
        object.__setattr__(
            self, "claim_count", None if claim_count is None else _read_only(claim_count)
        )
        object.__setattr__(self, "claims", claims)
        object.__setattr__(
            self, "start_date", None if start_date is None else _read_only(start_date)
        )

    def __len__(self) -> int:
        return int(self.policy_id.size)

    def __repr__(self) -> str:
        claims = (
            "claim_count=None"
            if self.claim_count is None
            else f"n_claims={int(self.claim_count.sum())}"
        )
        return (
            f"Dataset(n_policies={len(self)}, n_features={self.X.shape[1]}, "
            f"total_exposure={float(self.exposure.sum()):.6g}, {claims})"
        )

    def to_frame(self) -> pd.DataFrame:
        """Return the policies as one table (spec §6).

        Returns
        -------
        pandas.DataFrame
            One row per policy, in the order of the dataset, with a fresh
            ``RangeIndex``: ``policy_id`` (int64), the columns of `X`,
            ``exposure`` (float64), ``claim_count`` (int64; not for an
            unlabelled dataset) and, when the dataset has dates,
            ``start_date`` (``datetime64[s]``, pandas holds no
            ``datetime64[D]``; every value a midnight). This is the layout of
            freMTPL2freq-like data, ready for a formula interface or for
            writing to a file; the individual claims are the separate table
            `claims` (freMTPL2sev-like). The table is an independent copy:
            changing it does not change the dataset. It never holds the
            truth. `from_frame` is its inverse.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from insbench import Dataset
        >>> data = Dataset(
        ...     policy_id=np.array([1, 2, 3]),
        ...     X=pd.DataFrame({"driver_age": [23, 41, 67]}),
        ...     exposure=np.array([1.0, 0.5, 0.25]),
        ...     claim_count=np.array([0, 1, 0]),
        ... )
        >>> data.to_frame()
           policy_id  driver_age  exposure  claim_count
        0          1          23      1.00            0
        1          2          41      0.50            1
        2          3          67      0.25            0

        The datasets of a task end with the start dates:

        >>> from insbench import make_task
        >>> list(make_task(0, n_policies=10).data.to_frame().columns[-3:])
        ['exposure', 'claim_count', 'start_date']
        """
        frame = self.X.copy()
        frame.index = pd.RangeIndex(len(self))
        frame.insert(0, "policy_id", self.policy_id.copy())
        frame["exposure"] = self.exposure.copy()
        if self.claim_count is not None:
            frame["claim_count"] = self.claim_count.copy()
        if self.start_date is not None:
            frame["start_date"] = self.start_date.astype(_FRAME_DATE_UNIT)
        return frame

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        claims: pd.DataFrame | None = None,
        feature_dag: Mapping[str, Any] | None = None,
    ) -> "Dataset":
        """Build a dataset from a policies table, the inverse of `to_frame` (spec §14.10.2).

        Parameters
        ----------
        frame : pandas.DataFrame
            One row per policy, taken by position (the index is ignored), with
            the columns ``policy_id`` and ``exposure`` and optionally
            ``claim_count`` and ``start_date``; every other column is a
            feature of `X`, in frame order. Without ``claim_count`` the
            dataset is unlabelled. ``start_date`` may be of a time-zone-naive
            ``datetime64`` dtype of any unit, or text ``YYYY-MM-DD`` (as read
            from a CSV file).
        claims : pandas.DataFrame or None, default None
            The individual claims, as for the constructor; ``None`` for an
            unlabelled dataset. Keyword only.
        feature_dag : mapping or None, default None
            The value of ``Card.feature_dag`` (or the ``feature_dag`` of a
            suite's ``task.json``). Every column of `X` that its
            ``"features"`` describe gets the dtype it gives:
            ``"categorical"`` and ``"ordered categorical"`` columns become
            pandas ``Categorical`` with the listed categories in their order
            (a missing value stays missing); an ``"int64"`` column of an
            integer dtype becomes int64, while a float column stays float64
            and must hold whole numbers or missing values (the convention of
            observed data with missing values, spec §13.6); a ``"float64"``
            column becomes float64. Other columns are kept as given, as is
            every column without `feature_dag`. Keyword only.

        Returns
        -------
        Dataset
            The dataset, with new arrays and a new `X` with a fresh
            ``RangeIndex``.

        Raises
        ------
        TypeError
            If `frame` is not a DataFrame, an integer feature of `feature_dag`
            has neither an integer nor a float dtype, a float feature is not
            numeric, or a field has the wrong type for the constructor.
        ValueError
            If ``policy_id`` or ``exposure`` is missing, a column name
            repeats, a start date is neither a ``datetime64`` value nor text
            ``YYYY-MM-DD`` (a missing one included), a label lies outside
            the categories of `feature_dag`, an integer feature holds a
            non-integral value, `claims` is given without ``claim_count``, or
            a rule of the constructor fails.

        Examples
        --------
        >>> from insbench import Dataset, make_task
        >>> task = make_task(0, n_policies=1_000)
        >>> train, test = task.split()
        >>> dag = task.card().feature_dag
        >>> Dataset.from_frame(test.to_frame(), claims=test.claims, feature_dag=dag) == test
        True

        Without the column ``claim_count`` the dataset is unlabelled, as the
        published test part of a hidden suite task:

        >>> policies = test.to_frame().drop(columns="claim_count")
        >>> unlabelled = Dataset.from_frame(policies, feature_dag=dag)
        >>> unlabelled.claim_count is None, len(unlabelled) == len(test)
        (True, True)
        """
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"frame must be a pandas DataFrame, got {type(frame).__name__}")
        for required in ("policy_id", "exposure"):
            if required not in frame.columns:
                raise ValueError(
                    f"the frame has no column '{required}'; Dataset.from_frame needs policy_id "
                    "and exposure"
                )
        if not frame.columns.is_unique:
            repeated = [str(c) for c in frame.columns[frame.columns.duplicated()].unique()]
            raise ValueError(f"the frame has duplicate column names: {', '.join(repeated)}")
        features = [name for name in frame.columns if name not in _FRAME_FIELDS]
        # A new frame: without copy-on-write only a deep copy is independent of the caller's.
        X = frame[features].copy(deep=not _PANDAS_HAS_COPY_ON_WRITE)  # noqa: N806
        X.index = pd.RangeIndex(len(frame))
        if feature_dag is not None:
            for name, entry in _described_features(feature_dag).items():
                if name in X.columns:
                    X[name] = _typed_feature(name, X[name], entry)
        claim_count = (
            frame["claim_count"].to_numpy(copy=True) if "claim_count" in frame.columns else None
        )
        start_date = (
            _frame_start_dates(frame["start_date"]) if "start_date" in frame.columns else None
        )
        return cls(
            frame["policy_id"].to_numpy(copy=True),
            X,
            frame["exposure"].to_numpy(copy=True),
            claim_count,
            claims=claims,
            start_date=start_date,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Dataset):
            return NotImplemented
        if (self.claims is None) != (other.claims is None):
            return False
        if (self.start_date is None) != (other.start_date is None):
            return False
        if (self.claim_count is None) != (other.claim_count is None):
            return False  # two unlabelled datasets compare their other fields (spec §14.10.2)
        return bool(
            np.array_equal(self.policy_id, other.policy_id)
            and np.array_equal(self.exposure, other.exposure)
            and (self.claim_count is None or np.array_equal(self.claim_count, other.claim_count))
            and (self.start_date is None or np.array_equal(self.start_date, other.start_date))
            and self.X.equals(other.X)
            and (self.claims is None or self.claims.equals(other.claims))
        )

    def __reduce__(self) -> tuple[Any, ...]:
        # Rebuild through __init__ so that an unpickled or copied dataset is validated and
        # its arrays are read-only again (numpy does not keep that flag).
        return (type(self), tuple(getattr(self, field.name) for field in fields(self)))


def _described_features(feature_dag: object) -> Mapping[str, Any]:
    """Return ``feature_dag["features"]``, the descriptions of the features by column name."""
    described = feature_dag.get("features") if isinstance(feature_dag, Mapping) else None
    if not isinstance(described, Mapping):
        raise TypeError(
            "feature_dag must be a mapping with the mapping 'features', as Card.feature_dag, got "
            f"{type(feature_dag).__name__}"
        )
    return described


def _typed_feature(name: object, column: pd.Series, entry: object) -> Any:
    """Return a column of a policies table with the dtype that `feature_dag` gives it.

    Spec §14.10.2, rule 5: categorical columns by their categories, integer
    columns as int64 (float64 when they hold missing values) and float columns
    as float64; a column whose description has another dtype is kept as given.
    """
    dtype = entry.get("dtype") if isinstance(entry, Mapping) else None
    types = pd.api.types
    if dtype in ("categorical", "ordered categorical"):
        assert isinstance(entry, Mapping)
        categories = list(entry["categories"])
        # Checked before the conversion: pandas 3 warns on a label outside the categories.
        outside = np.asarray(column.notna(), dtype=np.bool_) & ~np.asarray(
            column.isin(categories), dtype=np.bool_
        )
        if outside.any():
            label = column.iloc[int(np.argmax(outside))]
            if isinstance(label, np.generic):  # the repr of the value, not of a numpy scalar
                label = label.item()
            raise ValueError(
                f"column '{name}' has the label {label!r}, which is not one of its "
                f"{len(categories)} categories in feature_dag"
            )
        return pd.Categorical(column, categories=categories, ordered=dtype != "categorical")
    if dtype == "int64":
        if types.is_integer_dtype(column.dtype) and not types.is_bool_dtype(column.dtype):
            if column.isna().any():  # a nullable integer column with missing values
                return column.to_numpy(dtype=np.float64, na_value=np.nan)
            values = column.to_numpy()
            if values.dtype.kind not in "iu":
                values = column.to_numpy(dtype=np.int64)
            return _integers(f"column '{name}'", values)
        if types.is_float_dtype(column.dtype):
            floats = column.to_numpy(dtype=np.float64, na_value=np.nan)
            bad = ~np.isnan(floats) & ~(np.isfinite(floats) & (floats == np.floor(floats)))
            if bad.any():
                raise ValueError(
                    f"column '{name}' is an integer feature in feature_dag but holds the "
                    f"non-integral value {floats[int(np.argmax(bad))].item()!r}"
                )
            return floats
        raise TypeError(
            f"column '{name}' is an integer feature in feature_dag but has the dtype {column.dtype}"
        )
    if dtype == "float64":
        if not types.is_numeric_dtype(column.dtype) or types.is_complex_dtype(column.dtype):
            raise TypeError(
                f"column '{name}' is a float feature in feature_dag but has the dtype "
                f"{column.dtype}"
            )
        return column.to_numpy(dtype=np.float64, na_value=np.nan)
    return column


def _frame_start_dates(column: pd.Series) -> Any:
    """Return the start dates of a policies table for the constructor (spec §14.10.2, rule 4).

    A column of text is parsed, ``YYYY-MM-DD`` only; any other column goes to
    the constructor as it is (`insbench.timeline.as_day_dates` checks it).
    """
    if not (column.dtype == object or isinstance(column.dtype, pd.StringDtype)):
        return column
    values = column.to_numpy(dtype=object)
    well_formed = np.fromiter(
        (isinstance(value, str) and _ISO_DAY.fullmatch(value) is not None for value in values),
        dtype=np.bool_,
        count=values.size,
    )
    text = pd.Series(np.where(well_formed, values, None), dtype=object)
    parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")  # 2024-02-30: NaT
    bad = ~well_formed | np.asarray(parsed.isna(), dtype=np.bool_)
    if bad.any():
        row = int(np.argmax(bad))
        raise ValueError(f"start_date must hold dates YYYY-MM-DD; row {row} holds {values[row]!r}")
    return parsed.to_numpy()


def _test_count(test_size: object, n_policies: int) -> int:
    """Return the number of test policies of a split, validating `test_size` (spec §3.1).

    The rule of both split kinds, `insbench.timeline.n_test_policies`.
    """
    return n_test_policies(test_size, n_policies)


def _join_columns(features: pd.DataFrame, noise: pd.DataFrame) -> pd.DataFrame:
    """Put the noise features to the right of the features without copying either block."""
    if noise.shape[1] == 0:
        return features
    if _PANDAS_HAS_COPY_ON_WRITE:
        return pd.concat([features, noise], axis=1)
    return pd.concat([features, noise], axis=1, copy=False)


def _positive_copy(name: str, values: object, size: int) -> FloatArray:
    """Return a read-only float64 copy of `values`: shape ``(size,)``, finite and positive."""
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be an array of real numbers, got dtype {array.dtype}")
    out = np.array(array, dtype=np.float64)  # always a copy: the caller keeps its array
    if out.shape != (size,):
        raise ValueError(f"{name} has shape {out.shape}, expected ({size},)")
    if not (np.isfinite(out).all() and (out > 0.0).all()):
        raise ValueError(f"{name} must be finite and strictly positive")
    out.flags.writeable = False
    return out


def _day_copy(name: str, values: object, size: int) -> npt.NDArray[np.int64]:
    """Return a read-only int64 copy of the integer array `values` of shape ``(size,)``."""
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must be an array of integers, got dtype {array.dtype}")
    if array.shape != (size,):
        raise ValueError(f"{name} has shape {array.shape}, expected ({size},)")
    if array.dtype.kind == "u" and array.size and int(array.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} has values that do not fit into int64")
    out = np.array(array, dtype=np.int64)  # always a copy: the caller keeps its array
    out.flags.writeable = False
    return out


def _frozen_copy(array: npt.NDArray[Any]) -> Any:
    """Return a read-only copy of `array`: the caller keeps its array and its flags."""
    out = np.array(array, copy=True)
    out.flags.writeable = False
    return out


def _check_observed(observed: object, data: Dataset) -> Observed:
    """Validate the observed records of a defect task against its clean data (spec §13.8).

    Returns an `Observed` with read-only copies of the three arrays (an unpickled one has
    writable arrays); the frame and the statistics are kept as given.
    """
    if not isinstance(observed, Observed):
        raise TypeError(
            f"observed must be an insbench.corruption.Observed or None, got "
            f"{type(observed).__name__}"
        )
    n = len(data)
    features = observed.X
    if not isinstance(features, pd.DataFrame) or len(features) != n:
        rows = f"{len(features):,} rows" if isinstance(features, pd.DataFrame) else "no frame"
        raise ValueError(f"observed.X must have the {n:,} rows of the policies, got {rows}")
    if list(features.columns) != list(data.X.columns):
        raise ValueError(
            "observed.X must have the columns of the clean X in their order, got "
            f"{[str(name) for name in features.columns]}"
        )
    days = np.asarray(observed.days)
    if days.dtype != np.int64 or days.shape != (n,):
        raise ValueError(
            f"observed.days must be int64 of shape ({n},), got {days.dtype} of shape {days.shape}"
        )
    clean = days_at_risk(data.exposure)
    if not ((days >= clean) & (days <= MAX_RECORDED_DAYS)).all():
        raise ValueError(
            "observed.days must lie between the clean days at risk D and "
            f"{MAX_RECORDED_DAYS}: recorded exposure artefacts only enlarge the period"
        )
    exposure = np.asarray(observed.exposure)
    if (
        exposure.dtype != np.float64
        or exposure.shape != (n,)
        or not np.array_equal(exposure, days / float(YEAR_DAYS))
    ):
        raise ValueError(f"observed.exposure must equal observed.days / {YEAR_DAYS}")
    duplicated = np.asarray(observed.duplicated)
    if duplicated.dtype != np.bool_ or duplicated.shape != (n,):
        raise ValueError(
            f"observed.duplicated must be bool of shape ({n},), got {duplicated.dtype} of "
            f"shape {duplicated.shape}"
        )
    n_copies = int(np.count_nonzero(duplicated))
    if n_copies and n >= COPY_ID_OFFSET:
        raise ValueError(
            f"a task with copies must have fewer than {COPY_ID_OFFSET} policies (copies get the "
            f"ids {COPY_ID_OFFSET} + policy_id), got {n}"
        )
    statistics = observed.statistics
    if not isinstance(statistics, ObservedStatistics) or (
        statistics.n_rows,
        statistics.n_copies,
    ) != (n + n_copies, n_copies):
        raise ValueError(
            "observed.statistics must count the records of observed: n_rows = n_policies + "
            "n_copies and n_copies = the number of duplicated policies"
        )
    return Observed(
        X=features,
        days=_frozen_copy(days),
        exposure=_frozen_copy(exposure),
        duplicated=_frozen_copy(duplicated),
        statistics=statistics,
    )


if TYPE_CHECKING:

    class _LabelledDataset(Dataset):
        """The type of the task's own data, whose claim counts are always known."""

        claim_count: npt.NDArray[np.int64]


def _package_version() -> str:
    # Imported here: the package imports this module while it is being initialised.
    import insbench

    return insbench.__version__


class Task:
    """One benchmark problem: a portfolio with observed claims and a known truth.

    Create tasks with `insbench.make_task`; the constructor is internal and
    its arguments may change. A task is immutable: the same call of
    `make_task` always gives the same task, and every method is deterministic.
    Nothing a caller does to an object the task hands out (`data`, the parts
    of `split`, the table of `truth`, `knobs`, `card`) changes the task: each
    one is a new object that shares no writable memory with it.

    The task keeps the truth of every policy apart from the data: the true
    annual claim frequency ``lambda_true``, the true mean claim amount
    ``mu_true`` and the true pure premium ``pp_true = lambda_true * mu_true``
    (spec §10.3). Models get datasets (`split`, `data`) that do not contain it;
    `evaluate`, `evaluate_severity` and `evaluate_pure_premium` compare
    predictions with it; `truth` hands it out on request; `ceilings` gives the
    best Score a linear and an additive model of the frequency can reach;
    `card` describes the world it comes from.

    A *defect task* (a task with a positive ``missing_rate``, ``error_rate``,
    ``duplicate_rate`` or ``exposure_error_rate``, spec §13) hands out
    observed records in `data` and `split`: features with missing values and
    input errors, the recorded exposure, and a zero-claim copy (``policy_id``
    ``1000000000 + i``) right after the original record of some policies
    ``i``. The truth, the claim counts, the claims and every evaluation stay
    those of the clean portfolio, which `clean_data` returns.

    Parameters
    ----------
    level : int
        The level the knobs started from.
    seed : int
        The sample seed.
    world : object
        The world, an internal object; it carries the resolved knobs and
        ``dgp_seed``.
    data : Dataset
        All policies, with ``policy_id`` equal to 1, 2, ..., n, without
        claims (``data.claims is None``): they are passed as `claim_policy`
        and `claim_amount`.
    lambda_true : numpy.ndarray
        The true annual claim frequency of the policies of `data`.
    mu_true : numpy.ndarray
        The true mean claim amount of the policies of `data`.
    claim_policy : numpy.ndarray
        The position (0 to n - 1) of the policy of every claim, in policy
        order: ``np.repeat(np.arange(n), data.claim_count)``.
    claim_amount : numpy.ndarray
        The amount of every claim, in the order of `claim_policy`; claim
        ``m`` (from 0) has ``claim_id`` ``m + 1``.
    start_day : numpy.ndarray
        The start day of every policy of `data`: integers from 0 to 1825,
        days since 2021-01-01. If ``data.start_date`` is not ``None`` it must
        be these dates.
    claim_offset : numpy.ndarray
        The day of every claim within its policy's period, in the order of
        `claim_policy`: integers from 0 to ``D - 1``, with ``D`` the days at
        risk of the policy (``exposure * 365``). The claim date is the start
        date plus the offset (spec §12.8).
    observed : object or None, default None
        The observed records of a defect task, an internal object; ``None`` for
        every other task. Its ``X`` has the rows of `data` and the columns of
        ``data.X`` in their order, its ``days`` are int64 between the clean
        days at risk and 448, its ``exposure`` is ``days / 365`` and its
        ``duplicated`` flags are bool, one per policy. The task keeps read-only
        copies of the three arrays.

    Attributes
    ----------
    level : int
        The level the knobs started from.
    n_policies : int
        Number of policies (distinct policies, without the copy records of a
        defect task).
    dgp_seed : int
        The seed of the world.
    seed : int
        The seed of the sample (start dates, features, exposure, claim
        counts, claim dates, claim amounts, random split).
    knobs : dict
        All resolved knobs by name: the level preset with the overrides
        applied. A new ``dict`` on every access.
    data : Dataset
        All policies of the task, unsplit, in the order of ``policy_id``
        (1 to ``n_policies``), with their start dates and their claims. A
        new, independent copy on every access. On a defect task, the observed
        records: each policy's original record, followed by its copy if it
        has one.

    See Also
    --------
    insbench.make_task : Create a task.

    Examples
    --------
    >>> from insbench import make_task
    >>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
    >>> task.level, task.n_policies, task.dgp_seed, task.seed
    (0, 2000, 7, 42)
    >>> task.knobs["target_freq"], task.knobs["signal_strength"]
    (0.1, 0.6)
    >>> task.data.X.shape  # all policies, unsplit
    (2000, 10)
    >>> train, test = task.split()
    >>> len(train), len(test)
    (1600, 400)
    >>> constant = [0.1] * len(test)  # a model that predicts 0.1 for everybody
    >>> report = task.evaluate(constant, on=test)
    >>> report.score < 0.05  # 1 = the truth, 0 = the best constant
    True
    >>> list(task.truth(test).columns)
    ['policy_id', 'lambda_true', 'mu_true', 'pp_true']
    >>> list(train.claims.columns)  # the individual claims of the training policies
    ['policy_id', 'claim_id', 'amount', 'claim_date']
    >>> str(train.start_date.min()) >= "2021-01-01"  # dates are kept outside X
    True
    """

    __slots__ = (
        "_achieved",
        "_claim_amount",
        "_claim_offset",
        "_claim_start",
        "_data",
        "_lambda_true",
        "_level",
        "_mu_true",
        "_observed",
        "_record_id",
        "_record_position",
        "_seed",
        "_start_day",
        "_world",
    )

    def __init__(
        self,
        *,
        level: int,
        seed: int,
        world: World,
        data: Dataset,
        lambda_true: FloatArray,
        mu_true: FloatArray,
        claim_policy: npt.NDArray[np.integer[Any]],
        claim_amount: FloatArray,
        start_day: npt.NDArray[np.integer[Any]],
        claim_offset: npt.NDArray[np.integer[Any]],
        observed: Observed | None = None,
    ) -> None:
        if not isinstance(world, World):
            raise TypeError(f"world must be a World, got {type(world).__name__}")
        if not isinstance(data, Dataset):
            raise TypeError(f"data must be a Dataset, got {type(data).__name__}")
        n = len(data)
        if n < 1 or not np.array_equal(data.policy_id, np.arange(1, n + 1, dtype=np.int64)):
            raise ValueError("the policies of a task are numbered 1, 2, ..., n_policies")
        if data.claims is not None:
            raise ValueError(
                "data must not carry claims (data.claims must be None): the claims of a task "
                "are passed as claim_policy and claim_amount"
            )
        counts = claim_counts(data, "Task")
        policy = np.asarray(claim_policy)
        if policy.dtype.kind not in "iu":
            raise TypeError(f"claim_policy must be an array of integers, got dtype {policy.dtype}")
        if not np.array_equal(policy, np.repeat(np.arange(n, dtype=np.int64), counts)):
            raise ValueError(
                "claim_policy must list the position of the policy of every claim, in policy "
                "order: np.repeat(np.arange(n_policies), data.claim_count)"
            )
        self._level = int(level)
        self._seed = check_seed(seed, "seed")
        self._world = world
        self._data = cast("_LabelledDataset", data)  # its claim counts were checked above
        self._lambda_true = _positive_copy("lambda_true", lambda_true, n)
        self._mu_true = _positive_copy("mu_true", mu_true, n)
        self._claim_amount = _positive_copy("claim_amount", claim_amount, policy.size)
        self._start_day = _day_copy("start_day", start_day, n)
        if not ((self._start_day >= 0) & (self._start_day < N_START_DAYS)).all():
            raise ValueError(f"start_day must be integers from 0 to {N_START_DAYS - 1}")
        if data.start_date is not None and not np.array_equal(
            data.start_date, dates_from_days(self._start_day)
        ):
            raise ValueError("data.start_date must be None or the dates of start_day")
        self._claim_offset = _day_copy("claim_offset", claim_offset, policy.size)
        if policy.size and not (
            (self._claim_offset >= 0).all()
            and (self._claim_offset < days_at_risk(data.exposure)[policy]).all()
        ):
            raise ValueError(
                "claim_offset must be integers from 0 to D - 1, D the days at risk of the "
                "claim's policy"
            )
        # Claims of the policy at position i: rows _claim_start[i] to _claim_start[i + 1] - 1.
        start = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=start[1:])
        start.flags.writeable = False
        self._claim_start = start
        self._achieved: dict[str, Any] | None = None
        # Spec §13.8: exactly the defect tasks hold the observed records.
        if (observed is not None) != has_defects(world.knobs):
            raise ValueError(
                "observed must be given iff a defect knob (missing_rate, error_rate, "
                "duplicate_rate, exposure_error_rate) is positive"
            )
        self._observed: Observed | None = None
        # The records of the observed data (spec §13.7): the position of each record's policy
        # and its policy_id (COPY_ID_OFFSET + i for the copy of policy i); None without defects.
        self._record_position: npt.NDArray[np.int64] | None = None
        self._record_id: npt.NDArray[np.int64] | None = None
        if observed is not None:
            self._observed = _check_observed(observed, data)
            position, record_id = record_layout(self._observed.duplicated)
            position.flags.writeable = False
            record_id.flags.writeable = False
            self._record_position = position
            self._record_id = record_id

    # --- attributes ------------------------------------------------------------------

    @property
    def level(self) -> int:
        """The level the knobs started from."""
        return self._level

    @property
    def n_policies(self) -> int:
        """Number of policies of the task; a copy record of a defect task is not one."""
        return len(self._data)

    @property
    def dgp_seed(self) -> int:
        """The seed of the world."""
        return self._world.dgp_seed

    @property
    def seed(self) -> int:
        """The seed of the sample: start dates, features, exposure, claims and random split."""
        return self._seed

    @property
    def knobs(self) -> dict[str, Any]:
        """All resolved knobs by name (a new ``dict`` on every access)."""
        return self._world.knobs.to_dict()

    @property
    def data(self) -> Dataset:
        """All policies of the task, unsplit, in the order of ``policy_id``.

        Every access returns a new, independent `Dataset`: its ``X`` is a copy
        of the task's features, its four arrays (``start_date`` included) are
        copies of the task's and its ``claims`` is a new table of all claims
        of the task (``claim_id`` 1 to the number of claims, in policy order,
        with their ``claim_date``), so nothing done to it
        (adding, overwriting or dropping columns of ``X`` or ``claims``,
        writing through ``X[col].to_numpy()``, setting an array writeable
        again) changes the task, its `split` or its evaluation methods.
        Under pandas 3 the copy of ``X`` is lazy (copy-on-write: data is
        copied only when one side writes to it); under pandas 2.2 it is a
        full copy, 126 MB and about 0.02 s for 1,000,000 policies with ten
        noise features. The four arrays add 32 MB at that size, the claims
        about 1.8 MB per 56,000 claims, and checking the claims about
        0.01 s. Keep a reference (``data = task.data``) instead of calling
        it in a loop.

        On a defect task (spec §13.8) these are the observed records, the
        original record of policy ``i`` (``policy_id`` ``i``) followed by its
        copy if it has one (``policy_id`` ``1000000000 + i``): the observed
        ``X`` (missing values and input errors), the recorded ``exposure``,
        the clean claim count of an original and 0 for a copy, the start
        date of the policy. ``claims`` is the table above, claims of the
        originals only. ``len(task.data)`` is ``n_policies`` plus the number
        of copies, and the copy of ``X`` is a full one (about 0.05 s for
        1,000,000 policies at level 4). `clean_data` gives the clean
        policies.

        Examples
        --------
        >>> from insbench import make_task
        >>> task = make_task(0, n_policies=2_000)
        >>> data = task.data  # one copy, kept
        >>> data.X.shape, list(data.X.columns[:3])
        ((2000, 10), ['driver_age', 'licence_years', 'bonus_malus'])

        The exposure, the claim counts and the start dates are not columns of
        ``X``. The observed claim frequency is claims per year of exposure:

        >>> round(float(data.claim_count.sum() / data.exposure.sum()), 3)
        0.122
        >>> str(data.start_date.min()) >= "2021-01-01"
        True

        A change to the copy does not reach the task:

        >>> data.X["driver_age"] = 0
        >>> bool((task.data.X["driver_age"] >= 18).all())
        True
        """
        if self._record_id is not None:
            return self._records(np.arange(self._record_id.size, dtype=np.intp))
        data = self._data
        return Dataset(
            policy_id=data.policy_id.copy(),
            # Under copy-on-write a shallow copy is a lazy one: a write to either frame
            # copies the data first. Without it, only a deep copy is independent.
            X=data.X.copy(deep=not _PANDAS_HAS_COPY_ON_WRITE),
            exposure=data.exposure.copy(),
            claim_count=data.claim_count.copy(),
            claims=self._claims_frame(np.arange(len(data), dtype=np.intp)),
            start_date=dates_from_days(self._start_day),
        )

    # --- splitting -------------------------------------------------------------------

    def split(self, kind: str = "random", test_size: float = 0.2) -> tuple[Dataset, Dataset]:
        """Split the policies into a training and a test dataset.

        Parameters
        ----------
        kind : str, default "random"
            ``"random"``: every policy is equally likely to be a test policy,
            independently of its features, exposure and claims.
            ``"out_of_time"``: the policies that start last are the test
            part, so every training policy starts on or before every test
            policy (spec §12.9).
        test_size : float, default 0.2
            Share of the policies in the test part, strictly between 0 and 1.
            The test part has ``floor(test_size * n_policies + 1/2)`` policies
            (the nearest integer, halves rounded up) and the training part has
            the rest; both must have at least one policy.

        Returns
        -------
        train, test : Dataset
            Two datasets that together hold every policy exactly once, each in
            increasing order of ``policy_id``, with a fresh ``RangeIndex`` on
            ``X``. Each carries the start dates and the claims of its policies
            (``claims``, in the order of its policies and, within a policy, by
            ``claim_id``), so the two tables of claims together hold every
            claim of the task exactly once. They own their data: changing one
            does not change the task.

            On a defect task (spec §13.8) the split is decided on the
            policies, with the same draws, so the test policies are those of
            the task with every defect knob at 0. The training part holds
            every record of its policies (each original record followed by
            its copy, if any, so its ``policy_id`` is not increasing), the
            test part the original record of each of its policies; the copies
            of test policies are in neither part, so no record of a test
            policy is in the training part.

        Raises
        ------
        NotImplementedError
            If `kind` is a split that arrives in a later version.
        TypeError
            If `kind` is not a string or `test_size` is not a real number.
        ValueError
            If `kind` is unknown, `test_size` is not in ``(0, 1)``, or a part
            would be empty.

        Notes
        -----
        Both splits are deterministic: they depend only on ``seed``,
        ``n_policies`` and `test_size`, so calling one twice gives equal
        datasets, and they do not depend on ``dgp_seed`` or the knobs. The
        test part of a larger `test_size` contains the test part of a smaller
        one. Neither is prefix-stable in ``n_policies``.

        The random split uses the sample stream ``split/random``, which no
        other part of the generator uses: one uniform number per policy is
        drawn, and the test part consists of the policies with the smallest
        numbers (ties go to the smaller ``policy_id``).

        The out-of-time split uses no stream (D-106). It orders the policies
        by start date, latest first, then by ``policy_id``
        (``numpy.lexsort((policy_id, -start_day))``) and puts the first ones
        in the test part, so ties on the boundary day go to the smaller
        ``policy_id``. Policies are split by start date (underwriting
        cohort): a training policy may still be at risk in the test window,
        and exposure is never cut. With `test_size` 0.2 the test part holds
        about the policies that start in 2025. Without drift the start dates
        are independent of the features, the exposure, the truth and the
        claims, so the out-of-time split has the distribution of a random
        split of the same sizes (a placebo): its Scores differ from those of
        the random split only by sampling noise.

        Examples
        --------
        >>> from insbench import make_task
        >>> task = make_task(0, n_policies=1_000)
        >>> train, test = task.split()
        >>> len(train), len(test)
        (800, 200)
        >>> small = task.split(test_size=0.1)[1]
        >>> bool(set(small.policy_id) <= set(test.policy_id))
        True
        >>> len(train.claims) + len(test.claims) == int(task.data.claim_count.sum())
        True

        Out of time, the test part starts on or after the last training start:

        >>> past, future = task.split("out_of_time")
        >>> len(past), len(future), bool(past.start_date.max() <= future.start_date.min())
        (800, 200, True)
        """
        if not isinstance(kind, str):
            raise TypeError(f"kind must be a str, got {type(kind).__name__}")
        available = ", ".join(repr(name) for name in SPLIT_KINDS)
        if kind in _FUTURE_SPLIT_KINDS:
            raise NotImplementedError(
                f"the split {kind!r} arrives in insbench {_FUTURE_SPLIT_KINDS[kind]}; "
                f"available now: {available}"
            )
        if kind not in SPLIT_KINDS:
            raise ValueError(f"unknown split kind {kind!r}; available now: {available}")
        n = self.n_policies
        if kind == "out_of_time":
            train, test = out_of_time_split(self._start_day, self._data.policy_id, test_size)
            return self._split_parts(train, test)
        n_test = _test_count(test_size, n)
        draws = sample_stream(self._seed, "split", "random").random(n)
        order = np.argsort(draws, kind="stable")
        in_test = np.zeros(n, dtype=np.bool_)
        in_test[order[:n_test]] = True
        return self._split_parts(np.flatnonzero(~in_test), np.flatnonzero(in_test))

    def _split_parts(
        self, train: npt.NDArray[np.intp], test: npt.NDArray[np.intp]
    ) -> tuple[Dataset, Dataset]:
        """Return the two parts of a split decided on the policies at `train` and `test`.

        Without defects the parts of v0.3 (`_part`). On a defect task (spec §13.8) the
        training part holds every record of its policies in record order, copies included,
        and the test part the original record of each of its policies.
        """
        if self._record_id is None or self._record_position is None:
            return self._part(train), self._part(test)
        in_test = np.zeros(self.n_policies, dtype=np.bool_)
        in_test[test] = True
        record_in_test = in_test[self._record_position]
        original = self._record_id <= self.n_policies
        return (
            self._records(np.flatnonzero(~record_in_test)),
            self._records(np.flatnonzero(record_in_test & original)),
        )

    def _records(self, records: npt.NDArray[np.intp]) -> Dataset:
        """Return the observed records at the given record indices as a dataset of its own.

        Defect tasks only (spec §13.7, §13.8): the observed ``X`` row, the recorded exposure
        and the start date of each record's policy; the clean claim count for an original
        and 0 for a copy; the claims of the originals, in their order.
        """
        observed, position_of, record_id = self._observed, self._record_position, self._record_id
        assert observed is not None
        assert position_of is not None
        assert record_id is not None
        positions = position_of[records]
        policy_id = record_id[records]
        original = policy_id <= self.n_policies
        features = observed.X.take(positions)
        features.index = pd.RangeIndex(positions.size)
        return Dataset(
            policy_id=policy_id,
            X=features,
            exposure=observed.exposure[positions],
            claim_count=np.where(original, self._data.claim_count[positions], np.int64(0)),
            claims=self._claims_frame(positions[original]),
            start_date=dates_from_days(self._start_day[positions]),
        )

    def _part(self, positions: npt.NDArray[np.intp], *, labelled: bool = True) -> Dataset:
        """Return the policies at the given positions as a dataset that owns its data.

        Without `labelled`, an unlabelled dataset: no claim counts and no claims.
        """
        data = self._data
        features = data.X.take(positions)
        features.index = pd.RangeIndex(positions.size)
        return Dataset(
            policy_id=data.policy_id[positions],
            X=features,
            exposure=data.exposure[positions],
            claim_count=data.claim_count[positions] if labelled else None,
            claims=self._claims_frame(positions) if labelled else None,
            start_date=dates_from_days(self._start_day[positions]),
        )

    # --- claims ----------------------------------------------------------------------

    def _claim_rows(self, positions: npt.NDArray[np.integer[Any]]) -> npt.NDArray[np.int64]:
        """Return the rows of the task's claims of the policies at `positions`, in their order.

        A position that appears k times gives its rows k times. O(len(positions) + rows).
        """
        counts = self._data.claim_count[positions]
        starts = self._claim_start[positions]
        # Row k of the output in the block of policy j is starts[j] + (k - first[j]).
        first = np.cumsum(counts) - counts
        rows: npt.NDArray[np.int64] = np.arange(int(counts.sum()), dtype=np.int64) + np.repeat(
            starts - first, counts
        )
        return rows

    def _claims_frame(self, positions: npt.NDArray[np.integer[Any]]) -> pd.DataFrame:
        """Return the claims table of the policies at `positions`, in new arrays."""
        rows = self._claim_rows(positions)
        counts = self._data.claim_count[positions]
        # claim_date = start_date of the policy + the claim's day offset (spec §12.8).
        claim_day = np.repeat(self._start_day[positions], counts) + self._claim_offset[rows]
        return pd.DataFrame(
            {
                "policy_id": np.repeat(self._data.policy_id[positions], counts),
                "claim_id": rows + 1,
                "amount": self._claim_amount[rows],
                "claim_date": dates_from_days(claim_day).astype(_FRAME_DATE_UNIT),
            }
        )

    # --- truth and evaluation --------------------------------------------------------

    def _positions(self, on: object, where: str, *, labels: bool) -> npt.NDArray[np.int64]:
        """Return the positions of the policies of the rows of `on` in the task, or reject `on`.

        The identity rule of D-037 (ids, exposure, claim count, start date) on a task
        without defects; on a defect task that of spec §13.8 (ids of originals and of
        existing copies, the record's claim count, start date; not the exposure). An
        unlabelled `on` skips the count comparison (spec §14.10.2); with `labels` it is
        refused right after the type check, by `unlabelled_error` of `where`.
        """
        if not isinstance(on, Dataset):
            raise TypeError(
                f"{where} expects a Dataset of this task (from Task.split or Task.data) "
                f"as `on`, got {type(on).__name__}"
            )
        if labels and on.claim_count is None:
            raise unlabelled_error(where)
        ids = on.policy_id
        if self._observed is None:
            positions = self._policy_positions(on)
            unit = "policies"
        else:
            positions = self._record_positions(on)
            unit = "records"
        if on.start_date is not None:
            # D-037 extended to the dates (spec §12.9); a dataset without dates is accepted.
            start_day = on.start_date.view(np.int64) - np.int64(ORIGIN.astype(np.int64))
            differs = self._start_day[positions] != start_day
            if differs.any():
                first = int(np.argmax(differs))
                raise ValueError(
                    f"the dataset does not belong to this task: the start_date of "
                    f"{int(np.count_nonzero(differs)):,} of its {ids.size:,} {unit} differs "
                    f"from the task's (first at index {first}: policy_id {int(ids[first])} has "
                    f"{on.start_date[first]}, the task has "
                    f"{dates_from_days(self._start_day[positions[first : first + 1]])[0]}); pass "
                    "a dataset of this task, with its start dates unchanged"
                )
        return positions

    def _policy_positions(self, on: Dataset) -> npt.NDArray[np.int64]:
        """Check the ids, exposures and claim counts of `on` by D-037 (a task without defects).

        The claim counts only if `on` has them (spec §14.10.2).
        """
        n = self.n_policies
        ids = on.policy_id
        unknown = (ids < 1) | (ids > n)
        if unknown.any():
            first = int(np.argmax(unknown))
            raise ValueError(
                f"the dataset does not belong to this task: {int(np.count_nonzero(unknown)):,} "
                f"of its {ids.size:,} policies are unknown (first at index {first}: policy_id "
                f"{int(ids[first])}; the task has the policies 1 to {n:,})"
            )
        positions: npt.NDArray[np.int64] = ids - 1
        compared: list[tuple[str, npt.NDArray[Any], npt.NDArray[Any]]] = [
            ("exposure", self._data.exposure, on.exposure)
        ]
        if on.claim_count is not None:  # an unlabelled dataset has no counts to compare
            compared.append(("claim_count", self._data.claim_count, on.claim_count))
        for name, mine, theirs in compared:
            differs = mine[positions] != theirs
            if differs.any():
                first = int(np.argmax(differs))
                raise ValueError(
                    f"the dataset does not belong to this task: the {name} of "
                    f"{int(np.count_nonzero(differs)):,} of its {ids.size:,} policies differs "
                    f"from the task's (first at index {first}: policy_id {int(ids[first])} has "
                    f"{theirs[first].item()!r}, the task has "
                    f"{mine[positions[first]].item()!r}); pass a dataset of this task, with "
                    "its exposure and claim counts unchanged"
                )
        return positions

    def _record_positions(self, on: Dataset) -> npt.NDArray[np.int64]:
        """Check the ids and claim counts of `on` by the rule of spec §13.8 (a defect task).

        A row is an original record (``policy_id`` ``i`` in 1 to n) or the copy of a
        policy that has one (``COPY_ID_OFFSET + i``); its claim count must be the record's,
        the clean count of the policy for an original and 0 for a copy. The exposure is not
        compared.
        """
        observed = self._observed
        assert observed is not None
        n = self.n_policies
        ids = on.policy_id
        original = (ids >= 1) & (ids <= n)
        # The policy of a copy id; -1 where the id is not above COPY_ID_OFFSET (no overflow).
        copy_position = np.full(ids.size, -1, dtype=np.int64)
        above = ~original & (ids > COPY_ID_OFFSET)
        copy_position[above] = ids[above] - (COPY_ID_OFFSET + 1)
        copy = above & (copy_position < n)
        copy[copy] = observed.duplicated[copy_position[copy]]
        unknown = ~(original | copy)
        if unknown.any():
            first = int(np.argmax(unknown))
            n_copies = observed.statistics.n_copies
            raise ValueError(
                f"the dataset does not belong to this task: {int(np.count_nonzero(unknown)):,} "
                f"of its {ids.size:,} records are unknown (first at index {first}: policy_id "
                f"{int(ids[first])}; the task has the policies 1 to {n:,} and {n_copies:,} "
                f"copy records, policy_id {COPY_ID_OFFSET} + i for a policy i with a copy)"
            )
        positions: npt.NDArray[np.int64] = np.where(original, ids - 1, copy_position)
        if on.claim_count is None:  # an unlabelled dataset has no counts to compare
            return positions
        expected = np.where(original, self._data.claim_count[positions], np.int64(0))
        differs = expected != on.claim_count
        if differs.any():
            first = int(np.argmax(differs))
            note = "; a copy record has claim_count 0" if copy[first] else ""
            raise ValueError(
                f"the dataset does not belong to this task: the claim_count of "
                f"{int(np.count_nonzero(differs)):,} of its {ids.size:,} records differs from "
                f"the task's (first at index {first}: policy_id {int(ids[first])} has "
                f"{on.claim_count[first].item()!r}, the task has {expected[first].item()!r}"
                f"{note}); pass a dataset of this task, with its claim counts unchanged"
            )
        return positions

    def evaluate(self, pred_rate: npt.ArrayLike, /, *, on: Dataset) -> metrics.Report:
        """Score predictions against the true frequency.

        Parameters
        ----------
        pred_rate : array-like
            Predicted annual claim frequency (not the expected number of
            claims), one finite, strictly positive number per policy of `on`,
            in the order of `on`. Positional only.
        on : Dataset
            The policies the predictions are for: a dataset of this task,
            usually the test part of `split`. Policies are identified by
            ``policy_id``, so any subset, reordering or resample of the
            policies of the task works, and so does a dataset with other
            features in ``X`` (``X`` is not looked at). Its exposure and claim
            counts must be those of the task. On a defect task (spec §13.8)
            its rows are records: original records and copies, each with its
            record's claim count (0 for a copy) and start date; the exposure
            is not compared, so a dataset with a cleaned exposure works too.

        Returns
        -------
        Report
            The report of `insbench.evaluate`, unchanged: Score, Excess,
            Gini, calibration and the rest. ``print(report)`` shows a compact
            table. The truth, the exposure and the claim counts are the
            task's clean values of each row's policy: on a defect task a
            copy row counts with its policy's clean exposure and claims, and
            ``total_exposure`` and the observed deviances are those of the
            clean exposure, not of ``on.exposure``.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`, or `pred_rate` is not numeric.
        ValueError
            If `on` has no claim counts (an unlabelled part, spec §14.10.2),
            does not belong to this task (unknown ``policy_id``, or an
            exposure, claim count or start date that differs from the task's)
            or has no policies, or if `pred_rate` has the wrong length or
            shape, or values that are missing, not finite or not positive.

        Examples
        --------
        >>> from insbench import make_task
        >>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
        >>> train, test = task.split()
        >>> rate = train.claim_count.sum() / train.exposure.sum()
        >>> report = task.evaluate([rate] * len(test), on=test)
        >>> report.n_policies, bool(report.excess > 0), bool(report.score <= 0)
        (400, True, True)
        """
        positions = self._positions(on, "Task.evaluate", labels=True)
        if positions.size == 0:
            raise ValueError("the dataset has no policies: there is nothing to evaluate")
        # The clean exposure and counts of the rows' policies (spec §13.8): on a task without
        # defects they equal on.exposure and on.claim_count (D-037), so the report is v0.3's.
        return metrics.evaluate(
            pred_rate,
            lambda_true=self._lambda_true[positions],
            exposure=self._data.exposure[positions],
            claim_count=self._data.claim_count[positions],
        )

    def _pp_true(self, positions: npt.NDArray[np.integer[Any]]) -> FloatArray:
        """Return ``lambda_true * mu_true`` at `positions`, as `World.pp_true` computes it."""
        with np.errstate(under="ignore"):  # only far outside the range of an insurance truth
            product: FloatArray = self._lambda_true[positions] * self._mu_true[positions]
        return product

    def evaluate_severity(self, pred_severity: npt.ArrayLike, /, *, on: Dataset) -> metrics.Report:
        """Score predicted mean claim amounts against the true severity (spec §10.7).

        The prediction is scored on every policy of `on`, also on those
        without claims, by the gamma deviance (Tweedie power 2) between
        ``mu_true`` and the prediction, weighted by the expected number of
        claims ``exposure * lambda_true``. Score 1 is the truth, Score 0 the
        best constant.

        Parameters
        ----------
        pred_severity : array-like
            Predicted mean amount of one claim, one finite, strictly positive
            number per policy of `on`, in the order of `on`. Positional only.
        on : Dataset
            The policies the predictions are for: a dataset of this task (see
            `evaluate`), usually the test part of `split`. Any subset,
            reordering or resample of the policies of the task works. The
            observed deviances use the task's own claims of these policies;
            ``on.claims`` is not looked at (like ``on.X``), so a resample
            (``claims=None``) works too, and a policy that appears ``k`` times
            in `on` contributes its claims ``k`` times.

        Returns
        -------
        Report
            The report of `insbench.evaluate_severity`, with
            ``target="severity"`` and ``power=2.0``: Score, Excess, Gini,
            calibration and the rest. The observed deviances are per observed
            claim and ``NaN`` when the policies of `on` have no claims.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`, or `pred_severity` is not numeric.
        ValueError
            If `on` has no claim counts (an unlabelled part, spec §14.10.2),
            does not belong to this task (unknown ``policy_id``, or an
            exposure, claim count or start date that differs from the task's)
            or has no policies, or if `pred_severity` has the wrong length or
            shape, or values that are missing, not finite or not positive.

        See Also
        --------
        evaluate : The claim frequency.
        evaluate_pure_premium : The expected total claim amount per year.

        Examples
        --------
        >>> from insbench import make_task
        >>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
        >>> train, test = task.split()
        >>> truth = task.truth(test)
        >>> task.evaluate_severity(truth["mu_true"], on=test).score  # the truth
        1.0
        >>> mean = train.claims["amount"].mean()  # the observed mean claim amount
        >>> report = task.evaluate_severity([mean] * len(test), on=test)
        >>> report.target, report.n_claims == len(test.claims), bool(report.score <= 0)
        ('severity', True, True)
        """
        positions = self._positions(on, "Task.evaluate_severity", labels=True)
        if positions.size == 0:
            raise ValueError("the dataset has no policies: there is nothing to evaluate")
        rows = self._claim_rows(positions)
        counts = self._data.claim_count[positions]  # clean, also for a copy row (spec §13.8)
        return metrics.evaluate_severity(
            pred_severity,
            mu_true=self._mu_true[positions],
            lambda_true=self._lambda_true[positions],
            exposure=self._data.exposure[positions],
            claim_count=counts,
            claim_policy=np.repeat(np.arange(positions.size), counts),
            claim_amount=self._claim_amount[rows],
        )

    def evaluate_pure_premium(
        self, pred_premium: npt.ArrayLike, /, *, on: Dataset, power: float = 1.5
    ) -> metrics.Report:
        """Score predicted pure premiums against the true pure premium (spec §10.7).

        The prediction of the expected total claim amount per year is scored
        by the Tweedie deviance of power `power` between ``pp_true`` and the
        prediction, weighted by the exposure. Score 1 is the truth, Score 0
        the best constant. The product of a frequency and a severity
        prediction is a pure-premium prediction.

        Parameters
        ----------
        pred_premium : array-like
            Predicted annual pure premium (expected total claim amount per
            year of exposure, not per policy), one finite, strictly positive
            number per policy of `on`, in the order of `on`. Positional only.
        on : Dataset
            The policies the predictions are for: a dataset of this task (see
            `evaluate_severity`). The observed deviances use the total amount
            of the task's own claims of each policy; ``on.claims`` is not
            looked at, and a policy that appears ``k`` times in `on` counts
            ``k`` times.
        power : float, default 1.5
            The Tweedie power, a real number in ``(1, 2)``.

        Returns
        -------
        Report
            The report of `insbench.evaluate_pure_premium`, with
            ``target="pure_premium"`` and the power.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`, `pred_premium` is not numeric or
            `power` is not a real number.
        ValueError
            If `on` has no claim counts (an unlabelled part, spec §14.10.2),
            does not belong to this task or has no policies, if
            `pred_premium` has the wrong length or shape, or values that are
            missing, not finite or not positive, or if `power` is outside
            ``(1, 2)``.

        See Also
        --------
        evaluate : The claim frequency.
        evaluate_severity : The mean claim amount.

        Examples
        --------
        >>> from insbench import make_task
        >>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
        >>> train, test = task.split()
        >>> truth = task.truth(test)
        >>> product = truth["lambda_true"] * truth["mu_true"]  # frequency times severity
        >>> task.evaluate_pure_premium(product, on=test).score
        1.0
        >>> rate = train.claims["amount"].sum() / train.exposure.sum()  # amount per year
        >>> report = task.evaluate_pure_premium([rate] * len(test), on=test, power=1.2)
        >>> report.target, report.power, bool(report.score <= 0)
        ('pure_premium', 1.2, True)
        """
        positions = self._positions(on, "Task.evaluate_pure_premium", labels=True)
        if positions.size == 0:
            raise ValueError("the dataset has no policies: there is nothing to evaluate")
        rows = self._claim_rows(positions)
        counts = self._data.claim_count[positions]  # clean, also for a copy row (spec §13.8)
        # The claims of a policy are summed in claim order, the same sum in every dataset.
        total_amount = np.bincount(
            np.repeat(np.arange(positions.size), counts),
            weights=self._claim_amount[rows],
            minlength=positions.size,
        )
        return metrics.evaluate_pure_premium(
            pred_premium,
            pp_true=self._pp_true(positions),
            exposure=self._data.exposure[positions],
            claim_count=counts,
            total_amount=total_amount,
            power=power,
        )

    def truth(self, on: Dataset) -> pd.DataFrame:
        """Return the true frequency, severity and pure premium of the policies of a dataset.

        The truth is available on purpose: the data is synthetic and meant
        for research. A model must not be given it.

        Parameters
        ----------
        on : Dataset
            A dataset of this task (see `evaluate`), for example ``task.data``
            for all policies. An unlabelled part of the task works too (its
            claim counts are not compared, spec §14.10.2).

        Returns
        -------
        pandas.DataFrame
            One row per policy of `on`, in its order, with a ``RangeIndex``
            (spec §10.5): ``policy_id`` (int64; the row's own id, so the copy
            record of a defect task keeps its id ``1000000000 + i`` and gets
            the truth of policy ``i``) and three float64 columns:

            * ``lambda_true``, the true annual claim frequency: the expected
              number of claims of the policy is ``exposure * lambda_true``;
            * ``mu_true``, the true mean amount of one claim: the expected
              total amount divided by the expected number of claims;
            * ``pp_true``, the true pure premium, ``lambda_true * mu_true``
              (computed exactly so): the expected total amount is
              ``exposure * pp_true``.

            All three are given the features, the start date and the exposure
            of the policy (spec §12.9). Under ``concept_drift`` the rate moves
            in calendar time and ``lambda_true`` is its average over the
            policy's period; under ``inflation`` ``mu_true`` is the mean claim
            amount over the period, weighted by the claim times. Without them
            (levels 0 to 3) they depend on the features alone. The table is a
            copy.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`.
        ValueError
            If `on` does not belong to this task.

        Examples
        --------
        >>> from insbench import make_task
        >>> task = make_task(0, n_policies=1_000)
        >>> truth = task.truth(task.data)
        >>> truth.shape, list(truth.columns)
        ((1000, 4), ['policy_id', 'lambda_true', 'mu_true', 'pp_true'])
        >>> bool((truth["pp_true"] == truth["lambda_true"] * truth["mu_true"]).all())
        True
        """
        positions = self._positions(on, "Task.truth", labels=False)
        return pd.DataFrame(
            {
                "policy_id": on.policy_id.copy(),
                "lambda_true": self._lambda_true[positions],
                "mu_true": self._mu_true[positions],
                "pp_true": self._pp_true(positions),
            }
        )

    def clean_data(self, on: Dataset) -> Dataset:
        """Return the clean data of the distinct policies of a dataset (spec §13.8).

        On a task with data defects (a positive ``missing_rate``,
        ``error_rate``, ``duplicate_rate`` or ``exposure_error_rate``) the
        datasets of `data` and `split` hold observed records. This method
        returns what those records stand for: the policies as the task
        generated them, without missing values, input errors, exposure
        artefacts or copies. It is the only way to see the clean features of
        a defect task. On a task without defects it returns the task's own
        values, equal to `on` for `data` or a part of `split`.

        Parameters
        ----------
        on : Dataset
            A dataset of this task (see `evaluate`): `data`, a part of
            `split`, or any subset, reordering or resample of their records.

        Returns
        -------
        Dataset
            One row per distinct policy of `on`, in the order of its first
            record in `on` (an original and its copy give one row, as do
            repeats of a policy): ``policy_id`` the policy's id (1 to
            ``n_policies``), the clean ``X`` with the dtypes of the task
            without defects and a fresh ``RangeIndex``, the clean exposure,
            the claim count and the claims of the policy (with their
            ``claim_date``) and its start date; for an unlabelled `on` an
            unlabelled dataset, without claim counts and claims (spec
            §14.10.2). A new dataset that shares no writable memory with the
            task. ``task.clean_data(task.data)`` is
            the ``data`` of the same task with every defect knob at 0, and
            likewise for both parts of both splits.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`.
        ValueError
            If `on` does not belong to this task.

        Notes
        -----
        For a dataset without repeated policies (a test part) the result is
        row-aligned with `on`, so ``task.evaluate(pred, on=test)`` equals
        ``task.evaluate(pred, on=task.clean_data(test))``: the evaluation
        always reads the clean values. A training part with copies or a
        resample gives fewer rows than `on`; to score it, pass `on` itself.

        Examples
        --------
        >>> from insbench import make_task
        >>> task = make_task(0, n_policies=1_000, dgp_seed=7, seed=42,
        ...                  overrides={"missing_rate": 0.1, "duplicate_rate": 0.05})
        >>> data = task.data  # observed records: each copy follows its original
        >>> task.n_policies, len(data), int(data.X["bonus_malus"].isna().sum())
        (1000, 1053, 107)
        >>> clean = task.clean_data(data)
        >>> len(clean), int(clean.X.isna().sum().sum()), str(clean.X["bonus_malus"].dtype)
        (1000, 0, 'int64')
        >>> twin = make_task(0, n_policies=1_000, dgp_seed=7, seed=42)  # no defects
        >>> clean == twin.data
        True
        >>> train, test = task.split()
        >>> pred = [0.1] * len(test)
        >>> task.evaluate(pred, on=test) == task.evaluate(pred, on=task.clean_data(test))
        True
        """
        positions = self._positions(on, "Task.clean_data", labels=False)
        # The first record of each policy, in the order of first appearance.
        _, first = np.unique(positions, return_index=True)
        return self._part(positions[np.sort(first)], labelled=on.claim_count is not None)

    def ceilings(self, *, on: Dataset) -> Ceilings:
        """Return the largest Score a linear and an additive model can reach on a dataset.

        The ceilings are those of the claim frequency (`evaluate`) only.
        insbench has none for the severity (`evaluate_severity`) or the pure
        premium (`evaluate_pure_premium`).

        The ceiling of a model class is the Score of its best predictor,
        ``1 - min Excess / Excess(c*)``: the Kullback-Leibler projection of the
        true frequency on the class (spec §9). It is the in-sample optimum of
        the class on `on`: a fitted model of the class stays below it by its
        estimation error plus any approximation error against the class, and
        the optimum overstates what unlimited training data would give by about
        0.003 on a 40,000-policy test part, more on small datasets. The levels
        are defined through these ceilings (spec §9).

        Parameters
        ----------
        on : Dataset
            A dataset of this task (see `evaluate`), usually the test part of
            `split`. The task's own features and exposure of its policies are
            used, not ``on.X`` and ``on.exposure``: on a defect task the
            ceilings are those of the clean data (spec §13.8).

        Returns
        -------
        Ceilings
            ``linear``: the class of the ``PoissonGLM`` design (39 columns);
            ``additive``: any function of each integer base feature, a cubic
            spline of the log density and one-hot categorical base features.
            Both are ``NaN`` when all true frequencies of `on` are equal.
            ``area``, the noise features and the high-cardinality columns
            ``vehicle_model`` and ``postcode`` are part of neither class (spec
            §12.6, D-097): at levels 3 and 4, one minus the additive ceiling
            holds the vehicle-model and postcode effects together with the
            interactions, at level 4 the concept drift as well.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`.
        ValueError
            If `on` has no claim counts (an unlabelled part, spec §14.10.2),
            does not belong to this task or has no policies.
        RuntimeError
            If a projection does not converge (not expected; please report).

        Notes
        -----
        Ceilings are diagnostics computed from the truth, not generated data:
        they are not part of the card. They are deterministic and do not
        depend on the order of the policies of `on` beyond rounding. At
        ``interaction_order`` 2 the truth is a sum of functions of pairs of
        features, so a pairwise class would reach 1; it is not computed. Cost:
        about 0.15 s for 40,000 policies, 0.75 s for 200,000 and 4.5 s (0.8 GB)
        for 1,000,000.

        Examples
        --------
        >>> from insbench import make_task
        >>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
        >>> train, test = task.split()
        >>> ceilings = task.ceilings(on=test)
        >>> round(ceilings.linear, 9)  # level 0 is log-linear in the GLM design
        1.0
        """
        positions = self._positions(on, "Task.ceilings", labels=True)
        if positions.size == 0:
            raise ValueError("the dataset has no policies: there are no ceilings to compute")
        features = self._data.X[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]].take(positions)
        features.index = pd.RangeIndex(positions.size)
        # The clean features and exposure of the rows' policies (spec §13.8).
        return class_ceilings(
            features, self._lambda_true[positions], self._data.exposure[positions]
        )

    # --- description -----------------------------------------------------------------

    def _statistics(self) -> dict[str, Any]:
        """Achieved statistics of the portfolio, computed once (spec §6.1, §10.6)."""
        if self._achieved is None:
            exposure = self._data.exposure
            counts = self._data.claim_count
            lam = self._lambda_true
            mu = self._mu_true
            amount = self._claim_amount
            n = self.n_policies
            total = float(exposure.sum())
            n_claims = int(counts.sum())
            expected = exposure * lam
            total_expected = float(expected.sum())
            total_amount = float(amount.sum())
            pp = self._pp_true(np.arange(n, dtype=np.intp))
            self._achieved = {
                "n_claims": n_claims,
                "total_exposure": total,
                "observed_frequency": n_claims / total,
                "expected_frequency": total_expected / total,
                "claim_share": int(np.count_nonzero(counts)) / n,
                "sd_log_lambda": float(np.std(np.log(lam))),
                "oracle_gini": metrics.gini(lam, lam, exposure),
                "mean_exposure": total / n,
                "full_year_share": int(np.count_nonzero(exposure == 1.0)) / n,
                "total_amount": total_amount,
                "observed_severity": total_amount / n_claims if n_claims else None,
                "expected_severity": float((expected * mu).sum()) / total_expected,
                "observed_pure_premium": total_amount / total,
                "expected_pure_premium": float((exposure * pp).sum()) / total,
                "sd_log_mu": float(np.std(np.log(mu))),
                "largest_claim_share": float(np.max(amount)) / total_amount if n_claims else None,
                # v0.3 (spec §12.11): the high-cardinality columns, None without the column.
                **self._level_counts("vehicle_model", "vehicle_models"),
                **self._level_counts("postcode", "postcodes"),
                # v0.3 (spec §12.9): the dates.
                **self._date_statistics(),
                # v0.4 (spec §13.11): the observed records, None without defects. A copy has
                # no claims, so the claims of the records are those of the policies.
                "observed": (
                    None
                    if self._observed is None
                    else self._observed.statistics.to_dict(n_claims=n_claims)
                ),
            }
        return copy.deepcopy(self._achieved)

    def _date_statistics(self) -> dict[str, Any]:
        """Compute the date statistics of ``calibration["achieved"]`` (spec §12.9).

        ``first_start_date`` and ``last_start_date`` (ISO strings), then
        ``by_start_year``: one entry per start year 2021 ... 2025 with the
        frequency and severity statistics of the policies that start in it,
        computed like the portfolio-wide ones; ``None`` ratios for a year
        without policies (``observed_severity`` also for a year without
        claims).
        """
        start = dates_from_days(self._start_day)
        year = start.astype("datetime64[Y]").astype(np.int64) + 1970
        claim_year = np.repeat(year, self._data.claim_count)
        exposure = self._data.exposure
        counts = self._data.claim_count
        expected = exposure * self._lambda_true
        expected_amount = expected * self._mu_true
        rows: list[dict[str, Any]] = []
        for label in _START_YEARS:
            chosen = year == label
            n_policies = int(np.count_nonzero(chosen))
            total = float(exposure[chosen].sum())
            n_claims = int(counts[chosen].sum())
            row: dict[str, Any] = {
                "year": label,
                "n_policies": n_policies,
                "total_exposure": total,
                "n_claims": n_claims,
                "observed_frequency": None,
                "expected_frequency": None,
                "observed_severity": None,
                "expected_severity": None,
            }
            if n_policies:
                total_expected = float(expected[chosen].sum())
                amount = float(self._claim_amount[claim_year == label].sum())
                row["observed_frequency"] = n_claims / total
                row["expected_frequency"] = total_expected / total
                row["observed_severity"] = amount / n_claims if n_claims else None
                row["expected_severity"] = float(expected_amount[chosen].sum()) / total_expected
            rows.append(row)
        return {
            "first_start_date": str(dates_from_days(np.min(self._start_day, keepdims=True))[0]),
            "last_start_date": str(dates_from_days(np.max(self._start_day, keepdims=True))[0]),
            "by_start_year": rows,
        }

    def _level_counts(self, column: str, prefix: str) -> dict[str, int | None]:
        """Count the labels of a high-cardinality column with a policy and with a claim.

        Returns ``<prefix>_with_policies`` and ``<prefix>_with_claims`` (spec
        §12.11): the number of categories of ``X[column]`` held by at least one
        policy, and by at least one policy with a claim; both ``None`` when
        ``X`` has no such column.
        """
        X = self._data.X  # noqa: N806
        if column not in X.columns:
            return {f"{prefix}_with_policies": None, f"{prefix}_with_claims": None}
        size = len(X[column].cat.categories)
        codes = X[column].cat.codes.to_numpy(dtype=np.intp)
        claimed = codes[self._data.claim_count > 0]
        return {
            f"{prefix}_with_policies": int(np.count_nonzero(np.bincount(codes, minlength=size))),
            f"{prefix}_with_claims": int(np.count_nonzero(np.bincount(claimed, minlength=size))),
        }

    def card(self) -> Card:
        """Describe the task and its world.

        Returns
        -------
        Card
            Versions, level, knobs, seeds, the feature DAG, the complete world
            (enough to evaluate the true frequency and severity again), the
            observation model of the data defects (``None`` without them),
            calibration targets and the statistics achieved on this portfolio,
            claims and high-cardinality columns included, with those of the
            observed records last, the data licence and the disclaimer (card
            schema version 4, spec §14.10.6). A new, independent card on every
            call; equal tasks give equal cards and byte-identical JSON. A task
            with a keyed sample seed (a hidden suite task) has no card:
            ``TypeError``.

        Examples
        --------
        >>> from insbench import make_task
        >>> card = make_task(0, n_policies=1_000, dgp_seed=7, seed=42).card()
        >>> card.level, card.n_policies, card.dgp_seed, card.seed
        (0, 1000, 7, 42)
        >>> card.calibration["targets"]["severity"]  # the knob target_sev
        2000.0
        >>> text = card.to_json()  # strict JSON, ready for a card.json file
        >>> card.corruption is None  # no data defects
        True
        >>> defects = {"missing_rate": 0.1, "missing_mechanism": "MNAR", "duplicate_rate": 0.05}
        >>> card = make_task(0, n_policies=1_000, dgp_seed=7, seed=42, overrides=defects).card()
        >>> card.corruption["missing"]["mechanism"], card.corruption["duplicates"]["id_offset"]
        ('MNAR', 1000000000)
        >>> observed = card.calibration["achieved"]["observed"]
        >>> observed["n_rows"] - observed["n_copies"]  # the original records
        1000
        """
        knobs = self._world.knobs
        return Card(
            insbench_version=_package_version(),
            numpy_version=np.__version__,
            level=self._level,
            n_policies=self.n_policies,
            dgp_seed=self.dgp_seed,
            seed=self._seed,
            knobs=knobs.to_dict(),
            feature_dag=feature_dag(knobs),
            world=self._world.to_dict(),
            calibration={
                "targets": {
                    "frequency": knobs.target_freq,
                    "sd_log_lambda": knobs.signal_strength,
                    "full_year_share": knobs.full_year_share,
                    "severity": knobs.target_sev,
                    "sd_log_mu": knobs.sev_signal_strength,
                },
                "achieved": self._statistics(),
            },
            corruption=_corruption_description(knobs, tuple(map(str, self._data.X.columns))),
        )

    # --- protocol --------------------------------------------------------------------

    def __repr__(self) -> str:
        data = self._data
        knobs = self.knobs
        preset = LEVELS.get(self._level)
        name = f" {preset.name!r}" if preset is not None else ""
        if isinstance(self._seed, KeyedSeed):
            # A hidden suite task: neither seed is printed, and no total of its data, from
            # which the published training part would give those of the test part (spec §14.5.5).
            return (
                f"Task(level={self._level}{name}, n_policies={self.n_policies:,}, "
                "dgp_seed=<hidden>, seed=<keyed>)"
            )
        lines = [
            f"Task(level={self._level}{name}, n_policies={self.n_policies:,}, "
            f"dgp_seed={self.dgp_seed}, seed={self._seed})"
        ]
        if preset is not None and preset.knobs is not None:
            defaults = preset.knobs.to_dict()
            changed = [f"{key}={value!r}" for key, value in knobs.items() if value != defaults[key]]
            if changed:
                lines.append(f"  overrides: {', '.join(changed)}")
        total = float(data.exposure.sum())
        n_claims = int(data.claim_count.sum())
        lines.append(
            f"  data: {data.X.shape[1]} features, {total:,.1f} policy-years, {n_claims:,} claims "
            f"(observed frequency {n_claims / total:.4f}, target_freq {knobs['target_freq']!r})"
        )
        if self._observed is not None:
            lines.append(f"  defects: {_describe_defects(self._observed.statistics)}")
        target_sev = f"target_sev {knobs['target_sev']!r}"
        if n_claims:
            amount = float(self._claim_amount.sum())
            lines.append(
                f"  amounts: {amount:,.2f} in total (observed severity {amount / n_claims:,.2f}, "
                f"{target_sev})"
            )
        else:
            lines.append(f"  amounts: none ({target_sev})")
        return "\n".join(lines)

    def __reduce__(self) -> tuple[Any, ...]:
        # A world is rebuilt from its description, exactly; the arrays travel as they are. The
        # positions of the claims follow from the claim counts.
        return (
            _restore_task,
            (
                self._level,
                self._seed,
                self._world.to_dict(),
                self._data,
                self._lambda_true,
                self._mu_true,
                self._claim_amount,
                self._start_day,
                self._claim_offset,
                self._observed,
            ),
        )


_ERRORS_DEFINITION: Final[str] = (
    "cell (i, c) of an eligible column c is selected iff u_sel < rate and takes the form "
    "min(K - 1, floor(K u_form)) of the K forms of c; substitution (a mistyped last digit): "
    "b = v mod 10, j = min(8, floor(9 u_val)), v' = v - b + (b + 1 + j) mod 10, then v' - 10 "
    "if v' > hi and v' + 10 if v' < lo, [lo, hi] the logical range of c; default and "
    "sentinel: the value of defaults and sentinels (a default equal to the clean value "
    "changes nothing); unit: density / density_divisor; wrong_level: the category code "
    "(g + s) mod L, s = -1 if u_val < 1/2 and +1 otherwise, the previous or next label of the "
    "category list, cyclically; u_sel, u_form and u_val are the uniforms of the three spawned "
    "children (select, form, value) of the stream of c; selection and values read the clean "
    "value, and a missing cell is NaN whatever its error"
)
_EXPOSURE_DEFINITION: Final[str] = (
    "full_term: recorded days 365; overlap: recorded days D + O, O = 1 + min(82, floor(83 w))"
)
_MISSING_DEFINITION: Final[str] = (
    "block b of policy i is missing iff U < rate * psi_b(i), U the i-th uniform of the stream "
    "of b, and then every column of b is NaN in the records of i; MCAR: psi = 1; MAR: psi = 1 "
    "+ (r(driver_age) + r(region) + r(start_day)) / 3 for every block, each mid-rank r in the "
    "order of mar_terms (r(start_day) = 1 - (2k + 1)/1826 for the start day k); MNAR: psi = 1 "
    "+ mnar_weight * mnar_direction * r(mnar_driver), psi = 1 for a block without a driver; "
    "r(v) = F(v-) + F(v) - 1 is the centred mid-rank of the clean value v under the "
    "population of the policies at covariate_drift 0, so that a cell that may be missing is "
    "missing with probability rate on average"
)
_EVALUATION: Final[str] = (
    "truth, evaluation and ceilings use the clean data; test parts hold original records only"
)


def _corruption_description(knobs: Knobs, columns: tuple[str, ...]) -> dict[str, Any] | None:
    """Return the ``corruption`` block of the card of a task (spec §13.11).

    `columns` are the columns of the task's ``X``, in order. ``None`` when
    every defect knob is 0; otherwise the keys ``order``, ``errors``,
    ``exposure``, ``missing``, ``duplicates`` and ``evaluation``, each defect
    block ``None`` when its knob is 0. Every value is a constant of spec
    §13.4-§13.7 or follows from the knobs and the columns: the block describes
    the observation model, not the realised defects (those are in
    ``calibration["achieved"]["observed"]``).
    """
    if not has_defects(knobs):
        return None
    errors = None
    if knobs.error_rate > 0.0:
        eligible = error_columns(columns)
        errors = {
            "rate": knobs.error_rate,
            "unit": "eligible cell",
            "columns": list(eligible),
            "forms": {name: list(ERROR_FORMS[name]) for name in eligible},
            "shares": "equal",
            "defaults": dict(ERROR_DEFAULTS),
            "sentinels": dict(ERROR_SENTINELS),
            "density_divisor": DENSITY_DIVISOR,
            "definition": _ERRORS_DEFINITION,
            "streams": {name: f"corruption/errors/{name}" for name in eligible},
        }
    exposure = None
    if knobs.exposure_error_rate > 0.0:
        exposure = {
            "rate": knobs.exposure_error_rate,
            "forms": list(EXPOSURE_FORMS),
            "shares": "equal",
            "definition": _EXPOSURE_DEFINITION,
            "stream": "corruption/exposure",
        }
    missing = None
    if knobs.missing_rate > 0.0:
        weight = 1.0 / _MAR_TERMS
        missing = {
            "rate": knobs.missing_rate,
            "mechanism": knobs.missing_mechanism,
            "always_observed": list(ANCHORS),
            "blocks": [
                {
                    "name": block.name,
                    "columns": list(block.columns),
                    "stream": block.stream,
                    "mnar_driver": block.driver,
                    "mnar_direction": block.direction,
                }
                for block in missing_blocks(columns)
            ],
            "mar_terms": [
                {"variable": "driver_age", "order": "ascending", "weight": weight},
                {"variable": "region", "order": list(MAR_REGION_ORDER), "weight": weight},
                {"variable": "start_day", "order": "descending", "weight": weight},
            ],
            "mnar_weight": MNAR_WEIGHT,
            "dtypes": missing_dtypes(columns, knobs.missing_rate),
            "definition": _MISSING_DEFINITION,
        }
    duplicates = None
    if knobs.duplicate_rate > 0.0:
        duplicates = {
            "rate": knobs.duplicate_rate,
            "copies_max": 1,
            "id_offset": COPY_ID_OFFSET,
            "placement": "right after the original record",
            "claims": "none: claim_count 0",
            "stream": "corruption/duplicates",
        }
    return {
        "order": ["errors", "exposure", "missing", "duplicates"],
        "errors": errors,
        "exposure": exposure,
        "missing": missing,
        "duplicates": duplicates,
        "evaluation": _EVALUATION,
    }


def _describe_defects(statistics: ObservedStatistics) -> str:
    """Summarise the defects of the observed records for `Task.__repr__` (spec §13.8)."""
    missing = 0 if statistics.missing is None else statistics.missing.cells
    wrong = (
        0
        if statistics.errors is None
        else sum(sum(forms.values()) for forms in statistics.errors.changed_cells.values())
    )
    artefacts = (
        0
        if statistics.exposure is None
        else statistics.exposure.full_term + statistics.exposure.overlap
    )
    return (
        f"{statistics.n_rows:,} records ({statistics.n_copies:,} copies), {missing:,} missing "
        f"cells, {wrong:,} wrong cells, {artefacts:,} exposure artefacts"
    )


def _restore_task(
    level: int,
    seed: int,
    world: Mapping[str, Any],
    data: Dataset,
    lambda_true: FloatArray,
    mu_true: FloatArray,
    claim_amount: FloatArray,
    start_day: npt.NDArray[np.int64],
    claim_offset: npt.NDArray[np.int64],
    observed: Observed | None = None,
) -> Task:
    """Rebuild a pickled or copied task; `observed` is that of a defect task (spec §13.8)."""
    return Task(
        level=level,
        seed=seed,
        world=World.from_dict(world),
        data=data,
        lambda_true=lambda_true,
        mu_true=mu_true,
        claim_policy=np.repeat(np.arange(len(data), dtype=np.int64), claim_counts(data, "Task")),
        claim_amount=claim_amount,
        start_day=start_day,
        claim_offset=claim_offset,
        observed=observed,
    )


def make_task(
    level: int = 0,
    *,
    n_policies: int = 100_000,
    dgp_seed: int = 0,
    seed: int = 0,
    overrides: Mapping[str, object] | None = None,
) -> Task:
    """Generate a task: a synthetic motor portfolio with known true frequency and severity.

    Parameters
    ----------
    level : int, default 0
        Difficulty level, a named preset of the knobs; `insbench.list_levels`
        shows them. Levels 0 to 4 are available.
    n_policies : int, default 100,000
        Number of policies, at least 1; below 1,000,000,000 when
        ``duplicate_rate`` is positive (copies get the ids 1000000000 +
        ``policy_id``).
    dgp_seed : int, default 0
        Chooses the world: the coefficients, shapes and interactions of the
        true frequency and of the true severity. In ``[0, 2**128)``.
    seed : int, default 0
        Chooses the sample drawn in that world: the start dates, the
        features, the exposure, the claim counts, the claim dates, the claim
        amounts and the splits. In ``[0, 2**128)``.
    overrides : mapping, optional
        Knob values that replace those of the level, by knob name, for example
        ``{"n_noise_features": 20, "frailty_var": 0.5}`` or
        ``{"severity_family": "lognormal", "tail_prob": 0.05}``.

    Returns
    -------
    Task
        The task. Its policies have ``policy_id`` 1 to `n_policies`; ``X``
        holds the ten features, then the categorical columns
        ``vehicle_model`` (when the knob ``n_vehicle_models`` is positive)
        and ``postcode`` (when ``n_postcodes`` is positive), then the noise
        features ``aux_01``, ``aux_02``, ... (spec §12.3);
        ``task.data.start_date`` holds the start dates,
        outside ``X``; ``task.data.claims`` lists the claims with
        ``claim_id`` 1 to the number of claims, in policy order (spec §10.4),
        and their ``claim_date``. With a positive defect knob, ``task.data``
        and the parts of ``task.split()`` hold the observed records and
        ``task.clean_data`` the clean policies (see below).

    Raises
    ------
    TypeError
        If an argument or a knob has the wrong type.
    ValueError
        If the level, `n_policies`, a seed or a knob value is out of range,
        or `overrides` names an unknown knob, or ``duplicate_rate`` is
        positive and `n_policies` is not below 1,000,000,000.
    NotImplementedError
        If the level or a knob arrives in a later version of insbench.
    insbench.WorldError
        If no world can be built for the knobs and `dgp_seed` (not expected
        at the presets; another `dgp_seed` gives another world).

    Warns
    -----
    insbench.ReproducibilityWarning
        Once per process, if the running numpy is not a verified numpy
        release (``docs/stability.md``): the data is generated as usual, but
        the promise that it equals the reference data holds only on a
        verified release (spec §14.11.4).

    Notes
    -----
    All arguments are validated before anything is generated.

    The two seeds never interact. The world depends only on `dgp_seed` and
    the knobs; the features, the exposure and the split depend only on `seed`
    and the knobs of the portfolio; the claim counts and amounts depend on
    both. The same arguments always give the same task. Across the platforms
    and numpy releases that ``docs/stability.md`` lists as verified, integer,
    categorical and date data are identical and floats agree to a relative
    tolerance of 1e-10.

    Every policy starts on a day from 2021-01-01 to 2025-12-31, drawn
    uniformly from the sample stream ``timeline/start``, and runs for its
    exposure times 365 days; each claim falls on a day of its policy's
    period, drawn from the stream ``claim_times`` (spec §12.8). These draws
    change no other value: without drift the start dates are independent of
    the features, the exposure, the truth and the claims, and the claim days
    are uniform on the period.

    Three knobs make the portfolio and the truth move in calendar time (spec
    §12.8), each 0 (off) at levels 0 to 3 and positive at level 4:

    * ``covariate_drift`` shifts the mix of the portfolio with the start
      date: drivers and vehicles get older, diesel gives way to hybrids,
      density rises. The truth stays the same function of the features.
    * ``concept_drift`` moves the true frequency from the world's to a
      second, drift world over the six years of the calendar, with a level
      trend. ``lambda_true`` is then the average of the rate over the policy's
      period, so the expected number of claims is still
      ``exposure * lambda_true``, and the claim days follow the rate within the
      period.
    * ``inflation`` multiplies every claim amount by the price index
      ``(1 + inflation) ** t`` at its claim time ``t`` (years since
      2021-01-01, price level 1 there); ``mu_true`` is the mean claim amount
      over the period, weighted by the claim times.

    Under concept drift or inflation the truth of a policy depends on its
    period as well as on its features (``task.data.start_date`` and the
    exposure); `Task.truth` returns these period values.

    The six severity knobs (``target_sev``, ``sev_signal_strength``,
    ``severity_family``, ``tail_prob``, ``tail_alpha``,
    ``freq_sev_dependence``) change only ``mu_true``, ``pp_true`` and the
    claim amounts: the policies table, ``lambda_true``, the claim counts and
    the split are the same for every value of them (spec §10.2).

    Four knobs add data defects, each 0 (off) at levels 0 to 3 and positive
    at level 4 (spec §13): ``missing_rate`` (missing values, by the
    ``missing_mechanism`` ``"MCAR"``, ``"MAR"`` or ``"MNAR"``),
    ``error_rate`` (input errors), ``duplicate_rate`` (zero-claim copies of
    policies, ``policy_id`` ``1000000000 + i`` right after the original
    record ``i``) and ``exposure_error_rate`` (a recorded exposure longer
    than the time at risk, up to 448/365). They change only the records that
    models see: ``task.data`` and the parts of ``task.split()``. The world,
    the clean portfolio, the truth, the claim counts, the claims and the
    split as a set of policies are those of the same call with every defect
    knob at 0, and every evaluation uses them (``task.clean_data`` returns
    the clean policies). The defects depend on `seed` and the clean
    portfolio only, never on the claims.

    A task with fewer policies is a prefix: the first ``m`` policies of an
    ``n``-policy task are the policies of the ``m``-policy task with the same
    other arguments (start dates, features, exposure, truth, claim counts and
    claims; not the splits). With defects, the records of the first ``m``
    policies, copies included, are the first records of the larger task.

    Cost: about 2 s and 0.7 GB for 1,000,000 policies at level 2 on one core
    (``benchmarks/generation.py``), of which the true severity and the claim
    amounts take about 0.6 s; about 2.7 s and 1.2 GB at level 4, of which
    the observation layer takes about 0.3 s.

    Examples
    --------
    >>> from insbench import make_task
    >>> task = make_task(level=1, n_policies=1_000, dgp_seed=7, seed=42,
    ...                  overrides={"n_noise_features": 3})
    >>> task.n_policies, task.data.X.shape
    (1000, (1000, 13))
    >>> list(task.data.X.columns[-4:])
    ['area', 'aux_01', 'aux_02', 'aux_03']
    >>> same = make_task(level=1, n_policies=1_000, dgp_seed=7, seed=42,
    ...                  overrides={"n_noise_features": 3})
    >>> same.data == task.data
    True
    >>> claims = task.data.claims
    >>> list(claims.columns), len(claims) == int(task.data.claim_count.sum())
    (['policy_id', 'claim_id', 'amount', 'claim_date'], True)
    >>> task.data.start_date[:3]
    array(['2025-09-04', '2024-05-31', '2024-09-10'], dtype='datetime64[D]')

    At level 3 the vehicle models and postcodes come before the noise
    features (``insbench.postcode_table`` gives the postcodes' coordinates):

    >>> geography = make_task(level=3, n_policies=1_000, dgp_seed=7, seed=42)
    >>> list(geography.data.X.columns[9:13])
    ['area', 'vehicle_model', 'postcode', 'aux_01']
    >>> len(geography.data.X["postcode"].cat.categories)  # the knob n_postcodes
    2000

    With drift the cohorts of later start years differ: here the expected
    frequency falls (the level trend) and the expected severity rises
    (inflation) from 2021 to 2025 (spec §12.8, §12.9):

    >>> drift = make_task(level=0, n_policies=1_000, dgp_seed=7, seed=42,
    ...                   overrides={"covariate_drift": 1, "concept_drift": 1, "inflation": 0.1})
    >>> by_year = drift.card().calibration["achieved"]["by_start_year"]
    >>> [round(row["expected_frequency"], 3) for row in by_year]
    [0.089, 0.07, 0.065, 0.06, 0.046]
    >>> [round(row["expected_severity"]) for row in by_year]
    [2163, 2210, 2439, 2807, 2808]

    Level 4 adds data defects to the records that models see; the truth and
    the evaluation stay clean (spec §13):

    >>> real = make_task(level=4, n_policies=1_000, dgp_seed=7, seed=42)
    >>> real.n_policies, len(real.data)  # with the copy records
    (1000, 1009)
    >>> observed, clean = real.data.X, real.clean_data(real.data).X
    >>> bool(observed.isna().any().any()), bool(clean.isna().any().any())  # missing values
    (True, False)
    """
    knobs = resolve_knobs(level, overrides)
    n = check_n_policies(n_policies)
    world_seed = check_seed(dgp_seed, "dgp_seed")
    sample_seed = check_seed(seed, "seed")
    check_copy_ids(n, knobs)  # spec §13.1 (D-130): a copy id never equals an original id
    check_numpy()  # spec §14.11.4: one ReproducibilityWarning per process on an unverified numpy

    world = build_world(knobs, world_seed)
    # Step 3 of spec §12.3: the start days, a draw of their own that no other draw depends on.
    start_day = sample_start_days(sample_seed, n)

    def feature_stream(name: str) -> np.random.Generator:
        return sample_stream(sample_seed, "features", name)

    def exposure_stream(name: str) -> np.random.Generator:
        return sample_stream(sample_seed, "exposure", name)

    # Step 4 of spec §12.3: the ten base features, then vehicle_model and postcode when their
    # counts are positive; the noise features follow them in X (_join_columns).
    features = sample_features(
        feature_stream,
        n,
        dependence_strength=knobs.dependence_strength,
        n_vehicle_models=knobs.n_vehicle_models,
        n_postcodes=knobs.n_postcodes,
        covariate_drift=knobs.covariate_drift,
        start_days=start_day,
    )
    noise = sample_noise_features(
        feature_stream,
        features,
        knobs.n_noise_features,
        dependence_strength=knobs.dependence_strength,
    )
    exposure = sample_exposure(exposure_stream, n, full_year_share=knobs.full_year_share)
    days = days_at_risk(exposure)  # D_i, exactly: exposure is D_i / 365 (spec §12.8)
    timeline = world.timeline
    mu0 = world.severity.mu0(features)
    slope: FloatArray | None = None  # b_i of the log rate; None without concept drift
    if timeline.concept_drift is None and timeline.inflation == 0.0:
        # Steps 7 and 9 of spec §12.3 without drift or inflation: the v0.2 truth, bit for bit.
        lambda_true = world.lambda_true(features)
        mu_true = mu0 * world.severity.dependence_factor  # what world.mu_true gives, bit for bit
    else:
        # The truth of the policy period (spec §12.8, D-086): lambda_period, which is
        # lambda_true bit for bit at concept_drift 0, and mu_period, with the factor F_i iff
        # inflation > 0; tau_i = k_i / 365 and e_i = D_i / 365, one IEEE division each.
        lambda_true, mu_true, b = world.period_truth(features, years(start_day), exposure)
        if timeline.concept_drift is not None:
            slope = b
    claim_count = sample_claim_counts(
        sample_seed, lambda_true, exposure, frailty_var=knobs.frailty_var
    )
    # The amounts share the frailty of the counts: the same draw of the stream 'frailty'
    # (spec §10.2), so the counts above do not depend on the severity knobs.
    theta = sample_frailty(sample_seed, n, knobs.frailty_var)
    claim_policy, claim_amount = sample_claim_amounts(
        sample_seed,
        mu0,
        claim_count,
        theta,
        family=knobs.severity_family,
        tail_prob=knobs.tail_prob,
        tail_alpha=knobs.tail_alpha,
        freq_sev_dependence=knobs.freq_sev_dependence,
        frailty_var=knobs.frailty_var,
    )
    # Step 10 of spec §12.3: one uniform per claim from the stream 'claim_times', in claim
    # order. Claim times have the density exp(b_i tau) on the policy's period; without concept
    # drift b_i = 0 and every claim day is uniform on the period.
    claim_offset, claim_time = sample_claim_timing(
        sample_seed, claim_policy, start_day, days, slope
    )
    # Step 11: the price index exp(iota t_m) at each claim time, one multiplication after the
    # product of spec §10.4, only when inflation > 0 (the amounts of v0.2 otherwise).
    if timeline.inflation > 0.0:
        claim_amount = inflate_amounts(claim_amount, claim_time, timeline.inflation)
    joined = _join_columns(features, noise)  # the clean X
    data = Dataset(
        policy_id=np.arange(1, n + 1, dtype=np.int64),
        X=joined,
        exposure=exposure,
        claim_count=claim_count,
        start_date=dates_from_days(start_day),
    )
    # Step 13 of spec §13.3: the observation layer reads the clean features (after any drift
    # transport, hc and noise columns joined), the clean days and the start days only. It is
    # called for defect tasks only: otherwise it returns None and creates no stream (D-024),
    # and skipping it spares its input checks (about 0.12 s for 1,000,000 policies).
    observed = (
        observe(joined, days, start_day, knobs=knobs, seed=sample_seed)
        if has_defects(knobs)
        else None
    )
    return Task(
        level=int(level),
        seed=sample_seed,
        world=world,
        data=data,
        lambda_true=lambda_true,
        mu_true=mu_true,
        claim_policy=claim_policy,
        claim_amount=claim_amount,
        start_day=start_day,
        claim_offset=claim_offset,
        observed=observed,
    )
