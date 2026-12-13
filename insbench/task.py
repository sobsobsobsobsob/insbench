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
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from insbench import metrics
from insbench.card import Card
from insbench.ceilings import Ceilings, class_ceilings
from insbench.claims import sample_claim_amounts, sample_claim_counts, sample_frailty
from insbench.config import LEVELS, check_n_policies, resolve_knobs
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    feature_dag,
    sample_exposure,
    sample_features,
    sample_noise_features,
)
from insbench.rng import check_seed, sample_stream
from insbench.world import World, build_world

__all__ = ["Dataset", "Task", "make_task"]

FloatArray = npt.NDArray[np.float64]

SPLIT_KINDS: Final[tuple[str, ...]] = ("random",)
"""Split kinds available in this version."""

_FUTURE_SPLIT_KINDS: Final[Mapping[str, str]] = {"out_of_time": "0.3"}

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
)

CLAIM_COLUMNS: Final[tuple[str, str, str]] = ("policy_id", "claim_id", "amount")
"""The columns of `Dataset.claims`, in their order."""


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


def _check_claims(
    claims: object, policy_id: npt.NDArray[np.int64], claim_count: npt.NDArray[np.int64]
) -> pd.DataFrame:
    """Validate the claims of a dataset and return them as a new frame (spec §10.5).

    Hash lookups and one ``bincount``: O(n + M) for n policies and M claims.
    """
    if not isinstance(claims, pd.DataFrame):
        raise TypeError(f"claims must be a pandas DataFrame or None, got {type(claims).__name__}")
    if len(claims.columns) != len(CLAIM_COLUMNS) or set(claims.columns) != set(CLAIM_COLUMNS):
        raise ValueError(
            "claims must have exactly the columns policy_id, claim_id and amount, got "
            f"{[str(name) for name in claims.columns]}"
        )
    size = len(claims)
    owner = _claim_integers("claims['policy_id']", claims["policy_id"], size)
    number = _claim_integers("claims['claim_id']", claims["claim_id"], size)
    amount = _claim_amounts(claims["amount"], size)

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
    return pd.DataFrame({"policy_id": owner, "claim_id": number, "amount": amount}, copy=True)


@dataclass(frozen=True, eq=False, repr=False)
class Dataset:
    """Policies as a model sees them: features, exposure, claim counts and claims.

    `insbench.Task.split` returns two datasets, train and test. All fields
    describe the same policies in the same order: row ``i`` of `X` belongs to
    ``policy_id[i]``, ``exposure[i]`` and ``claim_count[i]``, and `claims`
    lists the individual claims of these policies. Predictions are matched to
    a dataset by position.

    Parameters
    ----------
    policy_id : numpy.ndarray
        Policy identifiers, integers, shape ``(n,)``. Stored as int64.
    X : pandas.DataFrame
        Features only, one row per policy. The truth is never part of it: the
        columns ``policy_id``, ``exposure``, ``claim_count``, ``lambda_true``,
        ``mu_true`` and ``pp_true`` are rejected. The index is not used.
    exposure : numpy.ndarray
        Time at risk in years, finite and strictly positive, shape ``(n,)``.
        Stored as float64.
    claim_count : numpy.ndarray
        Observed number of claims, non-negative integers, shape ``(n,)``.
        Stored as int64.
    claims : pandas.DataFrame or None, default None
        The individual claims of the policies, one row per claim, with exactly
        the columns ``policy_id`` and ``claim_id`` (integers) and ``amount``
        (real numbers, finite and strictly positive), in any order. Every
        ``policy_id`` must be one of the dataset's, every policy must have
        exactly ``claim_count`` rows, and ``claim_id`` must be unique. Claims
        can be attached only when `policy_id` has no duplicates: a resample
        that repeats a policy would repeat its claims and their ``claim_id``;
        pass ``None`` for it (the evaluation methods of `insbench.Task` use
        the task's own claims anyway). ``None`` means that no claims are
        given. The datasets of a task always carry their claims.

    Attributes
    ----------
    claims : pandas.DataFrame or None
        A copy of the claims passed in, with the columns ``policy_id``
        (int64), ``claim_id`` (int64) and ``amount`` (float64) in this order,
        the rows in the order given and a fresh ``RangeIndex``; or ``None``.
        The datasets of a task list the claims in the order of the dataset's
        policies and, within a policy, by ``claim_id``, the task-wide claim
        number (spec §10.5).

    Raises
    ------
    TypeError
        If a field has the wrong type: `X` or `claims` is not a DataFrame, an
        array is not numeric, `policy_id` or `claim_count` is not of an
        integer dtype (float counts usually mean that a rate was passed), or
        a column of `claims` has the wrong dtype.
    ValueError
        If an array is not one-dimensional, the lengths differ, `X` has
        duplicate or reserved column names, an exposure is not finite and
        positive, or a claim count is negative; or if `claims` does not have
        exactly its three columns, has a repeated ``claim_id``, a claim of an
        unknown policy, a number of rows per policy other than its
        ``claim_count`` or an amount that is not finite and positive, or is
        given while `policy_id` has duplicates.

    Notes
    -----
    The dataset is immutable: fields cannot be reassigned and the three arrays
    are read-only views (the arrays passed in keep their own flags, and no
    data is copied when they already have the stored dtype). `X` is kept as
    given; do not modify it, or `claims`, in place. The datasets that a task
    hands out (`insbench.Task.data`, `insbench.Task.split`) share no writable
    memory with the task, so changing them, `X` and `claims` included, never
    changes the task.

    Validating `claims` costs O(n + M) for n policies and M claims (hash
    lookups), about 0.01 s for 1,000,000 policies.

    ``len(dataset)`` is the number of policies. Two datasets are equal when
    all their fields hold the same values, `claims` included; a dataset is
    not hashable.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench.task import Dataset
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
    >>> float(data.claim_count.sum() / data.exposure.sum())  # observed annual frequency
    0.5714285714285714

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
    """

    policy_id: npt.NDArray[np.int64]
    X: pd.DataFrame
    exposure: npt.NDArray[np.float64]
    claim_count: npt.NDArray[np.int64]
    claims: pd.DataFrame | None = None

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

        claim_count = _integers("claim_count", self.claim_count)
        if claim_count.size != n:
            raise ValueError(
                f"claim_count has length {claim_count.size:,} but policy_id has {n:,} entries"
            )
        negative = claim_count < 0
        if negative.any():
            raise ValueError(_first_bad("claim_count", claim_count, negative, "non-negative"))

        claims = None if self.claims is None else _check_claims(self.claims, policy_id, claim_count)

        object.__setattr__(self, "policy_id", _read_only(policy_id))
        object.__setattr__(self, "exposure", _read_only(exposure))
        object.__setattr__(self, "claim_count", _read_only(claim_count))
        object.__setattr__(self, "claims", claims)

    def __len__(self) -> int:
        return int(self.policy_id.size)

    def __repr__(self) -> str:
        return (
            f"Dataset(n_policies={len(self)}, n_features={self.X.shape[1]}, "
            f"total_exposure={float(self.exposure.sum()):.6g}, "
            f"n_claims={int(self.claim_count.sum())})"
        )

    def to_frame(self) -> pd.DataFrame:
        """Return the policies as one table (spec §6).

        Returns
        -------
        pandas.DataFrame
            One row per policy, in the order of the dataset, with a fresh
            ``RangeIndex``: ``policy_id`` (int64), the columns of `X`,
            ``exposure`` (float64) and ``claim_count`` (int64). This is the
            layout of freMTPL2freq-like data, ready for a formula interface or
            for writing to a file; the individual claims are the separate
            table `claims` (freMTPL2sev-like). The table is an independent
            copy: changing it does not change the dataset. It never holds the
            truth.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from insbench.task import Dataset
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
        """
        frame = self.X.copy()
        frame.index = pd.RangeIndex(len(self))
        frame.insert(0, "policy_id", self.policy_id.copy())
        frame["exposure"] = self.exposure.copy()
        frame["claim_count"] = self.claim_count.copy()
        return frame

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Dataset):
            return NotImplemented
        if (self.claims is None) != (other.claims is None):
            return False
        return bool(
            np.array_equal(self.policy_id, other.policy_id)
            and np.array_equal(self.exposure, other.exposure)
            and np.array_equal(self.claim_count, other.claim_count)
            and self.X.equals(other.X)
            and (self.claims is None or self.claims.equals(other.claims))
        )

    def __reduce__(self) -> tuple[Any, ...]:
        # Rebuild through __init__ so that an unpickled or copied dataset is validated and
        # its arrays are read-only again (numpy does not keep that flag).
        return (type(self), tuple(getattr(self, field.name) for field in fields(self)))


def _test_count(test_size: object, n_policies: int) -> int:
    """Return the number of test policies of a random split, validating `test_size`."""
    if isinstance(test_size, bool | np.bool_) or not isinstance(
        test_size, int | float | np.integer | np.floating
    ):
        raise TypeError(
            f"test_size must be a real number in (0, 1), got {type(test_size).__name__}"
        )
    share = float(test_size)
    if not (math.isfinite(share) and 0.0 < share < 1.0):
        raise ValueError(f"test_size must be a share of the policies in (0, 1), got {test_size!r}")
    n_test = math.floor(share * n_policies + 0.5)
    if not 1 <= n_test <= n_policies - 1:
        empty = "test" if n_test < 1 else "train"
        raise ValueError(
            f"test_size={test_size!r} leaves the {empty} part empty for a task of "
            f"{n_policies:,} policies; both parts need at least one policy"
        )
    return n_test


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
    ``mu_true`` and the true pure premium ``pp_true = lambda_true *
    mu_true`` (spec §10.3). Models get datasets (`split`, `data`) that do not
    contain it; `evaluate`, `evaluate_severity` and `evaluate_pure_premium`
    compare predictions with it; `truth` hands it out on request; `ceilings`
    gives the best Score a linear and an additive model of the frequency can
    reach; `card` describes the world it comes from.

    Parameters
    ----------
    level : int
        The level the knobs started from.
    seed : int
        The sample seed.
    world : insbench.world.World
        The world; it carries the resolved knobs and ``dgp_seed``.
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

    Attributes
    ----------
    level : int
        The level the knobs started from.
    n_policies : int
        Number of policies.
    dgp_seed : int
        The seed of the world.
    seed : int
        The seed of the sample (features, exposure, claim counts, claim
        amounts, split).
    knobs : dict
        All resolved knobs by name: the level preset with the overrides
        applied. A new ``dict`` on every access.
    data : Dataset
        All policies of the task, unsplit, in the order of ``policy_id``
        (1 to ``n_policies``), with their claims. A new, independent copy on
        every access.

    See Also
    --------
    insbench.make_task : Create a task.

    Examples
    --------
    >>> from insbench import make_task
    >>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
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
    ['policy_id', 'claim_id', 'amount']
    """

    __slots__ = (
        "_achieved",
        "_claim_amount",
        "_claim_start",
        "_data",
        "_lambda_true",
        "_level",
        "_mu_true",
        "_seed",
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
        counts = data.claim_count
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
        self._data = data
        self._lambda_true = _positive_copy("lambda_true", lambda_true, n)
        self._mu_true = _positive_copy("mu_true", mu_true, n)
        self._claim_amount = _positive_copy("claim_amount", claim_amount, policy.size)
        # Claims of the policy at position i: rows _claim_start[i] to _claim_start[i + 1] - 1.
        start = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=start[1:])
        start.flags.writeable = False
        self._claim_start = start
        self._achieved: dict[str, float | int | None] | None = None

    # --- attributes ------------------------------------------------------------------

    @property
    def level(self) -> int:
        """The level the knobs started from."""
        return self._level

    @property
    def n_policies(self) -> int:
        """Number of policies of the task."""
        return len(self._data)

    @property
    def dgp_seed(self) -> int:
        """The seed of the world."""
        return self._world.dgp_seed

    @property
    def seed(self) -> int:
        """The seed of the sample: features, exposure, claim counts, claim amounts and split."""
        return self._seed

    @property
    def knobs(self) -> dict[str, Any]:
        """All resolved knobs by name (a new ``dict`` on every access)."""
        return self._world.knobs.to_dict()

    @property
    def data(self) -> Dataset:
        """All policies of the task, unsplit, in the order of ``policy_id``.

        Every access returns a new, independent `Dataset`: its ``X`` is a copy
        of the task's features, its three arrays are copies of the task's and
        its ``claims`` is a new table of all claims of the task (``claim_id``
        1 to the number of claims, in policy order), so nothing done to it
        (adding, overwriting or dropping columns of ``X`` or ``claims``,
        writing through ``X[col].to_numpy()``, setting an array writeable
        again) changes the task, its `split` or its evaluation methods.
        Under pandas 3 the copy of ``X`` is lazy (copy-on-write: data is
        copied only when one side writes to it); under pandas 2.2 it is a
        full copy, 126 MB and about 0.02 s for 1,000,000 policies with ten
        noise features. The three arrays add 24 MB at that size, the claims
        about 1.3 MB per 56,000 claims, and checking the claims about
        0.01 s. Keep a reference (``data = task.data``) instead of calling
        it in a loop.
        """
        data = self._data
        return Dataset(
            policy_id=data.policy_id.copy(),
            # Under copy-on-write a shallow copy is a lazy one: a write to either frame
            # copies the data first. Without it, only a deep copy is independent.
            X=data.X.copy(deep=not _PANDAS_HAS_COPY_ON_WRITE),
            exposure=data.exposure.copy(),
            claim_count=data.claim_count.copy(),
            claims=self._claims_frame(np.arange(len(data), dtype=np.intp)),
        )

    # --- splitting -------------------------------------------------------------------

    def split(self, kind: str = "random", test_size: float = 0.2) -> tuple[Dataset, Dataset]:
        """Split the policies into a training and a test dataset.

        Parameters
        ----------
        kind : str, default "random"
            ``"random"``: every policy is equally likely to be a test policy,
            independently of its features, exposure and claims.
            ``"out_of_time"`` arrives in insbench 0.3.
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
            ``X``. Each carries the claims of its policies (``claims``, in the
            order of its policies and, within a policy, by ``claim_id``), so
            the two tables of claims together hold every claim of the task
            exactly once. They own their data: changing one does not change
            the task.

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
        The split is deterministic: it depends only on ``seed``,
        ``n_policies`` and `test_size`, so calling it twice gives equal
        datasets. It uses the sample stream ``split/random``, which no other
        part of the generator uses: one uniform number per policy is drawn,
        and the test part consists of the policies with the smallest numbers
        (ties go to the smaller ``policy_id``). Therefore the test part of a
        larger `test_size` contains the test part of a smaller one, and the
        split does not depend on ``dgp_seed`` or the knobs.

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
        n_test = _test_count(test_size, n)
        draws = sample_stream(self._seed, "split", "random").random(n)
        order = np.argsort(draws, kind="stable")
        in_test = np.zeros(n, dtype=np.bool_)
        in_test[order[:n_test]] = True
        return self._part(np.flatnonzero(~in_test)), self._part(np.flatnonzero(in_test))

    def _part(self, positions: npt.NDArray[np.intp]) -> Dataset:
        """Return the policies at the given positions as a dataset that owns its data."""
        data = self._data
        features = data.X.take(positions)
        features.index = pd.RangeIndex(positions.size)
        return Dataset(
            policy_id=data.policy_id[positions],
            X=features,
            exposure=data.exposure[positions],
            claim_count=data.claim_count[positions],
            claims=self._claims_frame(positions),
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
        return pd.DataFrame(
            {
                "policy_id": np.repeat(
                    self._data.policy_id[positions], self._data.claim_count[positions]
                ),
                "claim_id": rows + 1,
                "amount": self._claim_amount[rows],
            }
        )

    # --- truth and evaluation --------------------------------------------------------

    def _positions(self, on: object, where: str) -> npt.NDArray[np.int64]:
        """Return the positions of the policies of `on` in the task, or reject `on`."""
        if not isinstance(on, Dataset):
            raise TypeError(
                f"{where} expects a Dataset of this task (from Task.split or Task.data) "
                f"as `on`, got {type(on).__name__}"
            )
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
        for name, mine, theirs in (
            ("exposure", self._data.exposure, on.exposure),
            ("claim_count", self._data.claim_count, on.claim_count),
        ):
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

    def evaluate(self, pred_rate: npt.ArrayLike, *, on: Dataset) -> metrics.Report:
        """Score predictions against the true frequency.

        Parameters
        ----------
        pred_rate : array-like
            Predicted annual claim frequency (not the expected number of
            claims), one finite, strictly positive number per policy of `on`,
            in the order of `on`.
        on : Dataset
            The policies the predictions are for: a dataset of this task,
            usually the test part of `split`. Policies are identified by
            ``policy_id``, so any subset, reordering or resample of the
            policies of the task works, and so does a dataset with other
            features in ``X`` (``X`` is not looked at). Its exposure and claim
            counts must be those of the task.

        Returns
        -------
        Report
            The report of `insbench.metrics.evaluate`, unchanged: Score,
            Excess, Gini, calibration and the rest. ``print(report)`` shows a
            compact table.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`, or `pred_rate` is not numeric.
        ValueError
            If `on` does not belong to this task (unknown ``policy_id``, or
            an exposure or claim count that differs from the task's) or has
            no policies, or if `pred_rate` has the wrong length or shape, or
            values that are missing, not finite or not positive.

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
        positions = self._positions(on, "Task.evaluate")
        if positions.size == 0:
            raise ValueError("the dataset has no policies: there is nothing to evaluate")
        return metrics.evaluate(
            pred_rate,
            lambda_true=self._lambda_true[positions],
            exposure=on.exposure,
            claim_count=on.claim_count,
        )

    def _pp_true(self, positions: npt.NDArray[np.integer[Any]]) -> FloatArray:
        """Return ``lambda_true * mu_true`` at `positions`, as `World.pp_true` computes it."""
        with np.errstate(under="ignore"):  # only far outside the range of an insurance truth
            product: FloatArray = self._lambda_true[positions] * self._mu_true[positions]
        return product

    def evaluate_severity(self, pred_severity: npt.ArrayLike, *, on: Dataset) -> metrics.Report:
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
            number per policy of `on`, in the order of `on`.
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
            The report of `insbench.metrics.evaluate_severity`, with
            ``target="severity"`` and ``power=2.0``: Score, Excess, Gini,
            calibration and the rest. The observed deviances are per observed
            claim and ``NaN`` when the policies of `on` have no claims.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`, or `pred_severity` is not numeric.
        ValueError
            If `on` does not belong to this task (unknown ``policy_id``, or
            an exposure or claim count that differs from the task's) or has
            no policies, or if `pred_severity` has the wrong length or shape,
            or values that are missing, not finite or not positive.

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
        positions = self._positions(on, "Task.evaluate_severity")
        if positions.size == 0:
            raise ValueError("the dataset has no policies: there is nothing to evaluate")
        rows = self._claim_rows(positions)
        return metrics.evaluate_severity(
            pred_severity,
            mu_true=self._mu_true[positions],
            lambda_true=self._lambda_true[positions],
            exposure=on.exposure,
            claim_count=on.claim_count,
            claim_policy=np.repeat(np.arange(positions.size), on.claim_count),
            claim_amount=self._claim_amount[rows],
        )

    def evaluate_pure_premium(
        self, pred_premium: npt.ArrayLike, *, on: Dataset, power: float = 1.5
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
            number per policy of `on`, in the order of `on`.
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
            The report of `insbench.metrics.evaluate_pure_premium`, with
            ``target="pure_premium"`` and the power.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`, `pred_premium` is not numeric or
            `power` is not a real number.
        ValueError
            If `on` does not belong to this task or has no policies, if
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
        positions = self._positions(on, "Task.evaluate_pure_premium")
        if positions.size == 0:
            raise ValueError("the dataset has no policies: there is nothing to evaluate")
        rows = self._claim_rows(positions)
        # The claims of a policy are summed in claim order, the same sum in every dataset.
        total_amount = np.bincount(
            np.repeat(np.arange(positions.size), on.claim_count),
            weights=self._claim_amount[rows],
            minlength=positions.size,
        )
        return metrics.evaluate_pure_premium(
            pred_premium,
            pp_true=self._pp_true(positions),
            exposure=on.exposure,
            claim_count=on.claim_count,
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
            for all policies.

        Returns
        -------
        pandas.DataFrame
            One row per policy of `on`, in its order, with a ``RangeIndex``
            (spec §10.5): ``policy_id`` (int64) and three float64 columns:

            * ``lambda_true``, the true annual claim frequency: the expected
              number of claims of the policy is ``exposure * lambda_true``;
            * ``mu_true``, the true mean amount of one claim: the expected
              total amount divided by the expected number of claims;
            * ``pp_true``, the true pure premium, ``lambda_true * mu_true``
              (computed exactly so): the expected total amount is
              ``exposure * pp_true``.

            The table is a copy.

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
        positions = self._positions(on, "Task.truth")
        return pd.DataFrame(
            {
                "policy_id": on.policy_id.copy(),
                "lambda_true": self._lambda_true[positions],
                "mu_true": self._mu_true[positions],
                "pp_true": self._pp_true(positions),
            }
        )

    def ceilings(self, *, on: Dataset) -> Ceilings:
        """Return the largest Score a linear and an additive model can reach on a dataset.

        The ceilings are those of the claim frequency (`evaluate`) only: in
        insbench 0.2 there are no ceilings for the severity
        (`evaluate_severity`) or the pure premium (`evaluate_pure_premium`).

        The ceiling of a model class is the Score of its best predictor,
        ``1 - min Excess / Excess(c*)``: the Kullback-Leibler projection of
        the true frequency on the class (see `insbench.ceilings`). It is the
        in-sample optimum of the class on `on`: a fitted model of the class
        stays below it by its estimation error plus any approximation error
        against the class, and the optimum overstates what unlimited training
        data would give by about 0.003 on a 40,000-policy test part, more on
        small datasets. The levels are defined through these ceilings (spec
        §9).

        Parameters
        ----------
        on : Dataset
            A dataset of this task (see `evaluate`), usually the test part of
            `split`. The task's own features of its policies are used, not
            ``on.X``.

        Returns
        -------
        Ceilings
            ``linear``: the class of the ``PoissonGLM`` design (39 columns);
            ``additive``: any function of each integer feature, a cubic spline
            of the log density and one-hot categorical features. Both are
            ``NaN`` when all true frequencies of `on` are equal. ``area`` and
            the noise features are part of neither class.

        Raises
        ------
        TypeError
            If `on` is not a `Dataset`.
        ValueError
            If `on` does not belong to this task or has no policies.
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
        positions = self._positions(on, "Task.ceilings")
        if positions.size == 0:
            raise ValueError("the dataset has no policies: there are no ceilings to compute")
        features = self._data.X[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]].take(positions)
        features.index = pd.RangeIndex(positions.size)
        return class_ceilings(features, self._lambda_true[positions], on.exposure)

    # --- description -----------------------------------------------------------------

    def _statistics(self) -> dict[str, float | int | None]:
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
            }
        return dict(self._achieved)

    def card(self) -> Card:
        """Describe the task and its world.

        Returns
        -------
        Card
            Versions, level, knobs, seeds, the feature DAG, the complete world
            (enough to evaluate the true frequency and severity again),
            calibration targets and the statistics achieved on this portfolio,
            claims included, the data licence and the disclaimer (card schema
            version 2, spec §10.6). A new, independent card on every call;
            equal tasks give equal cards and byte-identical JSON.

        Examples
        --------
        >>> from insbench import make_task
        >>> card = make_task(0, n_policies=1_000, dgp_seed=7, seed=42).card()
        >>> card.level, card.n_policies, card.dgp_seed, card.seed
        (0, 1000, 7, 42)
        >>> card.calibration["targets"]["severity"]  # the knob target_sev
        2000.0
        >>> text = card.to_json()  # strict JSON, ready for a card.json file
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
            feature_dag=feature_dag(),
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
        )

    # --- protocol --------------------------------------------------------------------

    def __repr__(self) -> str:
        data = self._data
        knobs = self.knobs
        preset = LEVELS.get(self._level)
        name = f" {preset.name!r}" if preset is not None else ""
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
            ),
        )


def _restore_task(
    level: int,
    seed: int,
    world: Mapping[str, Any],
    data: Dataset,
    lambda_true: FloatArray,
    mu_true: FloatArray,
    claim_amount: FloatArray,
) -> Task:
    """Rebuild a pickled or copied task."""
    return Task(
        level=level,
        seed=seed,
        world=World.from_dict(world),
        data=data,
        lambda_true=lambda_true,
        mu_true=mu_true,
        claim_policy=np.repeat(np.arange(len(data), dtype=np.int64), data.claim_count),
        claim_amount=claim_amount,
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
        shows them. Levels 0 to 2 are available.
    n_policies : int, default 100,000
        Number of policies, at least 1.
    dgp_seed : int, default 0
        Chooses the world: the coefficients, shapes and interactions of the
        true frequency and of the true severity. In ``[0, 2**128)``.
    seed : int, default 0
        Chooses the sample drawn in that world: the features, the exposure,
        the claim counts, the claim amounts and the split. In
        ``[0, 2**128)``.
    overrides : mapping, optional
        Knob values that replace those of the level, by knob name, for example
        ``{"n_noise_features": 20, "frailty_var": 0.5}`` or
        ``{"severity_family": "lognormal", "tail_prob": 0.05}``.

    Returns
    -------
    Task
        The task. Its policies have ``policy_id`` 1 to `n_policies`; ``X``
        holds the ten features followed by the noise features ``aux_01``,
        ``aux_02``, ...; ``task.data.claims`` lists the claims with
        ``claim_id`` 1 to the number of claims, in policy order (spec §10.4).

    Raises
    ------
    TypeError
        If an argument or a knob has the wrong type.
    ValueError
        If the level, `n_policies`, a seed or a knob value is out of range,
        or `overrides` names an unknown knob.
    NotImplementedError
        If the level or a knob arrives in a later version of insbench.

    Notes
    -----
    All arguments are validated before anything is generated.

    The two seeds never interact. The world depends only on `dgp_seed` and
    the knobs; the features, the exposure and the split depend only on `seed`
    and the knobs of the portfolio; the claim counts and amounts depend on
    both. The same arguments always give the same task: integer and
    categorical data are identical on every platform and supported numpy
    version, floats agree to a relative tolerance of 1e-10.

    The six severity knobs (``target_sev``, ``sev_signal_strength``,
    ``severity_family``, ``tail_prob``, ``tail_alpha``,
    ``freq_sev_dependence``) change only ``mu_true``, ``pp_true`` and the
    claim amounts: the policies table, ``lambda_true``, the claim counts and
    the split are the same for every value of them (spec §10.2).

    A task with fewer policies is a prefix: the first ``m`` policies of an
    ``n``-policy task are the policies of the ``m``-policy task with the same
    other arguments (features, exposure, truth, claim counts and claims; not
    the split).

    Cost: about 2 s and 0.7 GB for 1,000,000 policies at level 2 on one core
    (``benchmarks/generation.py``), of which the true severity and the claim
    amounts take about 0.6 s.

    Examples
    --------
    >>> from insbench import make_task
    >>> task = make_task(level=2, n_policies=1_000, dgp_seed=7, seed=42,
    ...                  overrides={"n_noise_features": 3})
    >>> task.n_policies, task.data.X.shape
    (1000, (1000, 13))
    >>> list(task.data.X.columns[-4:])
    ['area', 'aux_01', 'aux_02', 'aux_03']
    >>> same = make_task(level=2, n_policies=1_000, dgp_seed=7, seed=42,
    ...                  overrides={"n_noise_features": 3})
    >>> same.data == task.data
    True
    >>> claims = task.data.claims
    >>> list(claims.columns), len(claims) == int(task.data.claim_count.sum())
    (['policy_id', 'claim_id', 'amount'], True)
    """
    knobs = resolve_knobs(level, overrides)
    n = check_n_policies(n_policies)
    world_seed = check_seed(dgp_seed, "dgp_seed")
    sample_seed = check_seed(seed, "seed")

    world = build_world(knobs, world_seed)

    def feature_stream(name: str) -> np.random.Generator:
        return sample_stream(sample_seed, "features", name)

    def exposure_stream(name: str) -> np.random.Generator:
        return sample_stream(sample_seed, "exposure", name)

    features = sample_features(feature_stream, n, dependence_strength=knobs.dependence_strength)
    noise = sample_noise_features(
        feature_stream,
        features,
        knobs.n_noise_features,
        dependence_strength=knobs.dependence_strength,
    )
    exposure = sample_exposure(exposure_stream, n, full_year_share=knobs.full_year_share)
    lambda_true = world.lambda_true(features)
    claim_count = sample_claim_counts(
        sample_seed, lambda_true, exposure, frailty_var=knobs.frailty_var
    )
    # The amounts share the frailty of the counts: the same draw of the stream 'frailty'
    # (spec §10.2), so the counts above do not depend on the severity knobs.
    theta = sample_frailty(sample_seed, n, knobs.frailty_var)
    mu0 = world.severity.mu0(features)
    mu_true = mu0 * world.severity.dependence_factor  # what world.mu_true gives, bit for bit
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
    data = Dataset(
        policy_id=np.arange(1, n + 1, dtype=np.int64),
        X=_join_columns(features, noise),
        exposure=exposure,
        claim_count=claim_count,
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
    )
