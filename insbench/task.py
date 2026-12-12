"""Tasks and the datasets handed to models (spec §3 and §6).

A `Task` is one generated benchmark problem: a world (chosen by ``dgp_seed``
and the knobs), a portfolio of policies drawn in it (chosen by ``seed``), the
observed claim counts and, kept apart, the true claim frequency of every
policy. `make_task` builds one.

A `Dataset` is what a model sees: the policies of a task, or of one part of
its split, with their features, exposure and observed claim counts. It never
holds the truth (invariant 4): the true frequency stays with the task, is
looked up by ``policy_id`` when predictions are evaluated, and is handed out
only by `Task.truth`.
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
from insbench.claims import sample_claim_counts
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


@dataclass(frozen=True, eq=False, repr=False)
class Dataset:
    """Policies as a model sees them: features, exposure and observed claim counts.

    `insbench.Task.split` returns two datasets, train and test. All fields
    describe the same policies in the same order: row ``i`` of `X` belongs to
    ``policy_id[i]``, ``exposure[i]`` and ``claim_count[i]``. Predictions are
    matched to a dataset by position.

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
        Individual claims (``policy_id``, ``claim_id``, ``amount``). Always
        ``None`` before insbench 0.2.

    Raises
    ------
    TypeError
        If a field has the wrong type: `X` or `claims` is not a DataFrame, an
        array is not numeric, or `policy_id` or `claim_count` is not of an
        integer dtype (float counts usually mean that a rate was passed).
    ValueError
        If an array is not one-dimensional, the lengths differ, `X` has
        duplicate or reserved column names, an exposure is not finite and
        positive, or a claim count is negative.

    Notes
    -----
    The dataset is immutable: fields cannot be reassigned and the three arrays
    are read-only views (the arrays passed in keep their own flags, and no
    data is copied when they already have the stored dtype). `X` is kept as
    given; do not modify it in place. The datasets that a task hands out
    (`insbench.Task.data`, `insbench.Task.split`) share no writable memory
    with the task, so changing them, `X` included, never changes the task.

    ``len(dataset)`` is the number of policies. Two datasets are equal when
    all their fields hold the same values; a dataset is not hashable.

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

        if self.claims is not None and not isinstance(self.claims, pd.DataFrame):
            raise TypeError(
                f"claims must be a pandas DataFrame or None, got {type(self.claims).__name__}"
            )

        object.__setattr__(self, "policy_id", _read_only(policy_id))
        object.__setattr__(self, "exposure", _read_only(exposure))
        object.__setattr__(self, "claim_count", _read_only(claim_count))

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
            for writing to a file. The table is an independent copy: changing
            it does not change the dataset. It never holds the truth.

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

    The task keeps the true annual claim frequency ``lambda_true`` of every
    policy apart from the data. Models get datasets (`split`, `data`) that do
    not contain it; `evaluate` compares predictions with it; `truth` hands it
    out on request; `ceilings` gives the best Score a linear and an additive
    model can reach; `card` describes the world it comes from.

    Parameters
    ----------
    level : int
        The level the knobs started from.
    seed : int
        The sample seed.
    world : insbench.world.World
        The world; it carries the resolved knobs and ``dgp_seed``.
    data : Dataset
        All policies, with ``policy_id`` equal to 1, 2, ..., n.
    lambda_true : numpy.ndarray
        The true annual claim frequency of the policies of `data`.

    Attributes
    ----------
    level : int
        The level the knobs started from.
    n_policies : int
        Number of policies.
    dgp_seed : int
        The seed of the world.
    seed : int
        The seed of the sample (features, exposure, claim counts, split).
    knobs : dict
        All resolved knobs by name: the level preset with the overrides
        applied. A new ``dict`` on every access.
    data : Dataset
        All policies of the task, unsplit, in the order of ``policy_id``
        (1 to ``n_policies``). A new, independent copy on every access.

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
    ['policy_id', 'lambda_true']
    """

    __slots__ = ("_achieved", "_data", "_lambda_true", "_level", "_seed", "_world")

    def __init__(
        self, *, level: int, seed: int, world: World, data: Dataset, lambda_true: FloatArray
    ) -> None:
        if not isinstance(world, World):
            raise TypeError(f"world must be a World, got {type(world).__name__}")
        if not isinstance(data, Dataset):
            raise TypeError(f"data must be a Dataset, got {type(data).__name__}")
        n = len(data)
        if n < 1 or not np.array_equal(data.policy_id, np.arange(1, n + 1, dtype=np.int64)):
            raise ValueError("the policies of a task are numbered 1, 2, ..., n_policies")
        truth = np.array(lambda_true, dtype=np.float64)
        if truth.shape != (n,):
            raise ValueError(f"lambda_true has shape {truth.shape}, expected ({n},)")
        if not (np.isfinite(truth).all() and (truth > 0.0).all()):
            raise ValueError("lambda_true must be finite and strictly positive")
        truth.flags.writeable = False
        self._level = int(level)
        self._seed = check_seed(seed, "seed")
        self._world = world
        self._data = data
        self._lambda_true = truth
        self._achieved: dict[str, float | int] | None = None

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
        """The seed of the sample: features, exposure, claim counts and split."""
        return self._seed

    @property
    def knobs(self) -> dict[str, Any]:
        """All resolved knobs by name (a new ``dict`` on every access)."""
        return self._world.knobs.to_dict()

    @property
    def data(self) -> Dataset:
        """All policies of the task, unsplit, in the order of ``policy_id``.

        Every access returns a new, independent `Dataset`: its ``X`` is a copy
        of the task's features and its three arrays are copies of the task's,
        so nothing done to it (adding, overwriting or dropping columns of
        ``X``, writing through ``X[col].to_numpy()``, setting an array
        writeable again) changes the task, its `split` or its `evaluate`.
        Under pandas 3 the copy of ``X`` is lazy (copy-on-write: data is
        copied only when one side writes to it); under pandas 2.2 it is a
        full copy, 126 MB and about 0.02 s for 1,000,000 policies with ten
        noise features. The three arrays add 24 MB at that size. Keep a
        reference (``data = task.data``) instead of calling it in a loop.
        """
        data = self._data
        return Dataset(
            policy_id=data.policy_id.copy(),
            # Under copy-on-write a shallow copy is a lazy one: a write to either frame
            # copies the data first. Without it, only a deep copy is independent.
            X=data.X.copy(deep=not _PANDAS_HAS_COPY_ON_WRITE),
            exposure=data.exposure.copy(),
            claim_count=data.claim_count.copy(),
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
            ``X``. They own their data: changing one does not change the task.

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

    def truth(self, on: Dataset) -> pd.DataFrame:
        """Return the true claim frequency of the policies of a dataset.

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
            One row per policy of `on`, in its order, with a ``RangeIndex``:
            ``policy_id`` (int64) and ``lambda_true`` (float64), the true
            annual claim frequency: the expected number of claims of the
            policy is ``exposure * lambda_true``. The table is a copy.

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
        >>> truth.shape, list(truth.columns), bool((truth["lambda_true"] > 0).all())
        ((1000, 2), ['policy_id', 'lambda_true'], True)
        """
        positions = self._positions(on, "Task.truth")
        return pd.DataFrame(
            {"policy_id": on.policy_id.copy(), "lambda_true": self._lambda_true[positions]}
        )

    def ceilings(self, *, on: Dataset) -> Ceilings:
        """Return the largest Score a linear and an additive model can reach on a dataset.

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

    def _statistics(self) -> dict[str, float | int]:
        """Achieved statistics of the portfolio, computed once."""
        if self._achieved is None:
            exposure = self._data.exposure
            counts = self._data.claim_count
            lam = self._lambda_true
            n = self.n_policies
            total = float(exposure.sum())
            n_claims = int(counts.sum())
            self._achieved = {
                "n_claims": n_claims,
                "total_exposure": total,
                "observed_frequency": n_claims / total,
                "expected_frequency": float((exposure * lam).sum()) / total,
                "claim_share": int(np.count_nonzero(counts)) / n,
                "sd_log_lambda": float(np.std(np.log(lam))),
                "oracle_gini": metrics.gini(lam, lam, exposure),
                "mean_exposure": total / n,
                "full_year_share": int(np.count_nonzero(exposure == 1.0)) / n,
            }
        return dict(self._achieved)

    def card(self) -> Card:
        """Describe the task and its world.

        Returns
        -------
        Card
            Versions, level, knobs, seeds, the feature DAG, the complete world
            (enough to evaluate the true frequency again), calibration targets
            and the statistics achieved on this portfolio, the data licence
            and the disclaimer. A new, independent card on every call; equal
            tasks give equal cards and byte-identical JSON.

        Examples
        --------
        >>> from insbench import make_task
        >>> card = make_task(0, n_policies=1_000, dgp_seed=7, seed=42).card()
        >>> card.level, card.n_policies, card.dgp_seed, card.seed
        (0, 1000, 7, 42)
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
        return "\n".join(lines)

    def __reduce__(self) -> tuple[Any, ...]:
        # A world is rebuilt from its description, exactly; the arrays travel as they are.
        return (
            _restore_task,
            (self._level, self._seed, self._world.to_dict(), self._data, self._lambda_true),
        )


def _restore_task(
    level: int, seed: int, world: Mapping[str, Any], data: Dataset, lambda_true: FloatArray
) -> Task:
    """Rebuild a pickled or copied task."""
    return Task(
        level=level, seed=seed, world=World.from_dict(world), data=data, lambda_true=lambda_true
    )


def make_task(
    level: int = 0,
    *,
    n_policies: int = 100_000,
    dgp_seed: int = 0,
    seed: int = 0,
    overrides: Mapping[str, object] | None = None,
) -> Task:
    """Generate a task: a synthetic motor portfolio with a known true claim frequency.

    Parameters
    ----------
    level : int, default 0
        Difficulty level, a named preset of the knobs; `insbench.list_levels`
        shows them. Levels 0 to 2 are available.
    n_policies : int, default 100,000
        Number of policies, at least 1.
    dgp_seed : int, default 0
        Chooses the world: the coefficients, shapes and interactions of the
        true frequency. In ``[0, 2**128)``.
    seed : int, default 0
        Chooses the sample drawn in that world: the features, the exposure,
        the claim counts and the split. In ``[0, 2**128)``.
    overrides : mapping, optional
        Knob values that replace those of the level, by knob name, for example
        ``{"n_noise_features": 20, "frailty_var": 0.5}``.

    Returns
    -------
    Task
        The task. Its policies have ``policy_id`` 1 to `n_policies`; ``X``
        holds the ten features followed by the noise features ``aux_01``,
        ``aux_02``, ...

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
    and the knobs of the portfolio; the claim counts depend on both. The same
    arguments always give the same task: integer and categorical data are
    identical on every platform and supported numpy version, floats agree to
    a relative tolerance of 1e-10.

    A task with fewer policies is a prefix: the first ``m`` policies of an
    ``n``-policy task are the policies of the ``m``-policy task with the same
    other arguments (features, exposure, truth and claim counts; not the
    split).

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
    data = Dataset(
        policy_id=np.arange(1, n + 1, dtype=np.int64),
        X=_join_columns(features, noise),
        exposure=exposure,
        claim_count=claim_count,
    )
    return Task(level=int(level), seed=sample_seed, world=world, data=data, lambda_true=lambda_true)
