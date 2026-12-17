r"""Missing values of the observation layer (spec §13.6, v0.4, D-136).

Missing values are the third step of the observation layer (spec §13.3): the
masks read the **clean** features and the start days, and a masked cell of
the observed record becomes NaN, whatever its input error. Nothing here reads
the counts, the claims, the truth or the world; the integration
(`insbench.corruption`) calls `missing_masks` on the clean ``X`` and
`apply_missing` on the ``X`` after the input errors.

Blocks
------
Missingness comes by **source block**: a source (a registration lookup, a
geocoding) fails as a whole, so the present columns of a block are missing
together. The blocks, in this order (`BLOCKS`), with their columns in ``X``
order (only the present ones; `missing_blocks`):

=============  ==========================================  ==============  ======
block          columns                                     MNAR driver     sign
=============  ==========================================  ==============  ======
``licence``    ``licence_years``                           licence years   -1
``history``    ``bonus_malus``                             bonus-malus     +1
``vehicle``    ``vehicle_age``, ``vehicle_power``,         vehicle age     -1
               ``vehicle_brand``, ``fuel``,
               ``vehicle_model``
``location``   ``density``, ``area``, ``postcode``         ``area`` code   -1
``auxiliary``  every ``aux_*`` column                      none            --
=============  ==========================================  ==============  ======

The anchors `ANCHORS` (``driver_age`` and ``region``) are never missing; the
*eligible* columns (`eligible_columns`) are every other column of ``X``.

Probability and mask
--------------------
For policy :math:`i` and a present block :math:`b`, with :math:`U_{ib}` the
:math:`i`-th value of one ``random(n)`` of the sample stream
``corruption/missing/<b>``,

.. math::

    \pi_{ib} = p\,\psi_b(i), \qquad M_{ib} = \mathbb 1[U_{ib} < \pi_{ib}],

with :math:`p` the ``missing_rate`` and the tilt :math:`\psi_b(i)` of the
mechanism (`MISSING_MECHANISMS`):

* ``"MCAR"``: :math:`\psi = 1`;
* ``"MAR"``: :math:`\psi = 1 + (r_\text{age}(A_i) + r_\text{reg}(\text{region}_i)
  + s_\text{start}(k_i))/3`, the same for every block, with
  :math:`s_\text{start}(k) = 1 - (2k + 1)/1826` (older drivers, rural regions
  and earlier cohorts miss more; the regions are ranked in the order of
  decreasing median density, `MAR_REGION_ORDER`);
* ``"MNAR"``: :math:`\psi = 1 + \kappa_\text{M}\,\sigma_b\,r_b(v_{ib})`, with
  :math:`\kappa_\text{M}` = `MNAR_WEIGHT` = 0.8, the sign :math:`\sigma_b`
  (`MNAR_DIRECTIONS`) and the block's own clean driver :math:`v_{ib}`
  (`MNAR_DRIVERS`); :math:`\psi = 1` for ``auxiliary``.

Every :math:`r_V(v) = F_V(v^-) + F_V(v) - 1` is the centred mid-rank of a
variable under the **canonical population** :math:`\mathcal P`, the law of one
policy's features and start day at ``covariate_drift`` 0, which does not
depend on ``dependence_strength``, ``full_year_share``, ``n_noise_features``
or the hc counts (`population_table`). Since
:math:`\mathbb E_{\mathcal P}[r_V(V)] = 0` exactly, :math:`\mathbb E[\psi] = 1`
under every mechanism, and every eligible cell is missing with probability
exactly :math:`p` at ``covariate_drift`` 0. Each mid-rank lies in
:math:`(-1, 1)`, so :math:`0 < \psi < 2` and :math:`\pi < 1` at
:math:`p \le 0.5`.

Streams and reproducibility
---------------------------
* A stream ``corruption/missing/<b>`` is created only when :math:`p > 0` and
  block :math:`b` has a column in ``X``, in the block order, and makes one
  ``random(n)`` draw (spec §13.2). At :math:`p = 0` nothing is drawn.
* Every mask is :math:`\mathbb 1[U < p\psi]` on a uniform that depends on
  neither the rate nor the mechanism, and :math:`\psi` is a function of the
  policy's own clean values. So the masks are prefix-stable in ``n``, nested
  across :math:`p` for a fixed mechanism (a correctly rounded product is
  monotone), the three mechanisms share the same :math:`U`, and the masks do
  not depend on ``dgp_seed`` or on the other defect knobs.
* The tables come from ``betainc``, ``gammainc``, ``gammaincc``, ``pdtrc``,
  the Poisson pmf, ``ndtr``, ``exp``, ``log`` and ``pow``, whose last bit may
  differ between platforms; a mask can then flip only if :math:`U_{ib}` lies
  within about :math:`10^{-16}` (relative) of :math:`\pi_{ib}`.

dtypes
------
The dtype of an observed column depends on the rate and the column only,
never on the realised masks (`missing_dtypes`): at :math:`p > 0` the four
eligible integer columns (`INTEGER_COLUMNS`) are float64 (exact integers and
NaN), the categorical columns keep their clean dtype (NaN is code -1), and
``density`` and the ``aux_*`` columns stay float64; ``driver_age`` stays
int64 and ``region`` keeps its dtype. At :math:`p = 0` every dtype is the
clean one.

This module imports none of `insbench.claims`, `insbench.severity`,
`insbench.metrics` and `insbench.world` (spec §13.3, D-143).

Examples
--------
>>> import numpy as np
>>> from insbench.missingness import apply_missing, missing_masks
>>> from insbench.portfolio import sample_features
>>> from insbench.rng import sample_stream
>>> X = sample_features(
...     lambda name: sample_stream(0, "features", name), 1000, dependence_strength=1.0
... )
>>> start_day = np.arange(1000) % 1826
>>> masks = missing_masks(X, start_day, rate=0.1, mechanism="MNAR", seed=0)
>>> list(masks)
['licence', 'history', 'vehicle', 'location']
>>> observed = apply_missing(X, masks, rate=0.1)
>>> str(observed["licence_years"].dtype), str(observed["driver_age"].dtype)
('float64', 'int64')
>>> bool((observed["vehicle_brand"].isna() == masks["vehicle"]).all())
True
"""

import functools
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import special

from insbench.config import _V04_INTERVALS, MISSING_MECHANISMS
from insbench.portfolio import (
    _AGE_BETA,
    _AGE_MAX,
    _AGE_MIN,
    _AREA_THRESHOLDS,
    _BM_BONUS_YEARS,
    _BM_CLAIM_RATE,
    _BM_MAX,
    _BM_MAX_CLAIMS,
    _BM_NOVICE_EXTRA_RATE,
    _BM_NOVICE_YEARS,
    _DENSITY_LOG_SD,
    _LICENCE_DELAY_MEAN,
    _REGION_MEDIAN_DENSITY,
    _VEHICLE_AGE_GAMMA,
    _VEHICLE_AGE_MAX,
    CATEGORIES,
    FEATURES,
    HIGH_CARDINALITY_FEATURES,
    _bonus_malus_table,
    _region_probability,
    category_codes,
)
from insbench.rng import check_seed, sample_stream
from insbench.timeline import N_START_DAYS

__all__ = [
    "ANCHORS",
    "BLOCKS",
    "BLOCK_COLUMNS",
    "INTEGER_COLUMNS",
    "MAR_REGION_ORDER",
    "MAX_MISSING_RATE",
    "MISSING_MECHANISMS",
    "MNAR_DIRECTIONS",
    "MNAR_DRIVERS",
    "MNAR_WEIGHT",
    "POPULATION_VARIABLES",
    "MissingBlock",
    "PopulationTable",
    "apply_missing",
    "eligible_columns",
    "missing_blocks",
    "missing_dtypes",
    "missing_masks",
    "missing_probabilities",
    "population_table",
]

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
BoolArray: TypeAlias = NDArray[np.bool_]

# --- constants (spec §13.6; the weights and directions are provisional) ---------------

BLOCKS: Final[tuple[str, ...]] = ("licence", "history", "vehicle", "location", "auxiliary")
"""The missingness blocks, in the order of spec §13.6 (and of their stream creation)."""

BLOCK_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "licence": ("licence_years",),
        "history": ("bonus_malus",),
        "vehicle": ("vehicle_age", "vehicle_power", "vehicle_brand", "fuel", "vehicle_model"),
        "location": ("density", "area", "postcode"),
        "auxiliary": (),
    }
)
"""The named columns of each block; ``auxiliary`` holds every ``aux_*`` column instead.

A block's columns in a given ``X`` are those of this list (or the ``aux_*``
columns) that ``X`` has, in ``X`` order (`missing_blocks`).
"""

ANCHORS: Final[tuple[str, ...]] = ("driver_age", "region")
"""The columns that are never missing; they anchor ``"MAR"``."""

INTEGER_COLUMNS: Final[tuple[str, ...]] = (
    "licence_years",
    "bonus_malus",
    "vehicle_age",
    "vehicle_power",
)
"""The eligible integer columns: float64 (exact integers and NaN) when the rate is positive."""

_CATEGORICAL_COLUMNS: Final[frozenset[str]] = frozenset(
    {"vehicle_brand", "fuel", "area", *HIGH_CARDINALITY_FEATURES}
)

MNAR_DRIVERS: Final[Mapping[str, str | None]] = MappingProxyType(
    {
        "licence": "licence_years",
        "history": "bonus_malus",
        "vehicle": "vehicle_age",
        "location": "area",
        "auxiliary": None,
    }
)
"""The clean column whose mid-rank tilts a block under ``"MNAR"`` (``None``: no tilt)."""

MNAR_DIRECTIONS: Final[Mapping[str, int | None]] = MappingProxyType(
    {"licence": -1, "history": 1, "vehicle": -1, "location": -1, "auxiliary": None}
)
r""":math:`\sigma_b` under ``"MNAR"``: -1 means that low driver values miss more."""

MNAR_WEIGHT: Final[float] = 0.8
r""":math:`\kappa_\text{M}`, the strength of the ``"MNAR"`` tilt *(prov.)*."""

MAR_REGION_ORDER: Final[tuple[str, ...]] = (
    "R05",
    "R13",
    "R01",
    "R19",
    "R08",
    "R16",
    "R11",
    "R03",
    "R17",
    "R10",
    "R20",
    "R06",
    "R14",
    "R04",
    "R12",
    "R18",
    "R07",
    "R15",
    "R02",
    "R09",
)
"""The regions in the order of decreasing median density (spec §4.3): the mid-rank order.

Under ``"MAR"`` a region late in this order (rural) misses more.
"""

MAX_MISSING_RATE: Final[float] = _V04_INTERVALS["missing_rate"][1]  # 0.5, one source
r"""Largest ``missing_rate``: with :math:`\psi < 2` it keeps :math:`\pi < 1`."""

POPULATION_VARIABLES: Final[tuple[str, ...]] = (
    "driver_age",
    "licence_years",
    "bonus_malus",
    "vehicle_age",
    "area",
    "region",
)
"""The variables with a mid-rank table: the ``"MAR"`` anchors and the ``"MNAR"`` drivers."""

_MAR_TERMS: Final = 3.0  # psi = 1 + (r_age + r_reg + s_start) / 3: weights 1/3 each (prov.)
_AUX_COLUMN: Final = re.compile(r"aux_[0-9]{2,}")
_BLOCK_OF: Final[Mapping[str, str]] = MappingProxyType(
    {column: block for block, columns in BLOCK_COLUMNS.items() for column in columns}
)

# --- validation ----------------------------------------------------------------------


def _check_rate(value: object) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"rate must be a real number, got {value!r} ({type(value).__name__})")
    try:
        rate = float(value)
    except OverflowError:
        rate = np.inf
    if not np.isfinite(rate):
        raise ValueError(f"rate must be a finite number, got {value!r}")
    if not 0.0 <= rate <= MAX_MISSING_RATE:
        raise ValueError(f"rate must be in [0, {MAX_MISSING_RATE}], got {value!r}")
    return rate + 0.0  # turns -0.0 into 0.0


def _check_mechanism(value: object) -> str:
    choices = ", ".join(repr(name) for name in MISSING_MECHANISMS)
    if not isinstance(value, str):
        raise TypeError(
            f"mechanism must be a str, one of {choices}, got {value!r} ({type(value).__name__})"
        )
    if value not in MISSING_MECHANISMS:
        raise ValueError(f"mechanism must be one of {choices} (case-sensitive), got {value!r}")
    return str(value)


def _check_frame(X: object) -> pd.DataFrame:  # noqa: N803
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"X must be a pandas DataFrame, got {type(X).__name__}")
    return X


def _check_clean_frame(X: object) -> pd.DataFrame:  # noqa: N803
    frame = _check_frame(X)
    absent = [name for name in FEATURES if name not in frame.columns]
    if absent:
        raise ValueError(f"X lacks the base features {absent}; the masks need all of {FEATURES}")
    return frame


def _check_start_day(values: object, n: int) -> IntArray:
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"start_day must be an array of integers, got dtype {array.dtype}")
    if array.shape != (n,):
        raise ValueError(f"start_day must have shape ({n},), one per policy, got {array.shape}")
    last = N_START_DAYS - 1
    if n and not (int(array.min()) >= 0 and int(array.max()) <= last):
        raise ValueError(f"start_day must be integers from 0 to {last}")
    return np.asarray(array, dtype=np.int64)


def _integer_column(frame: pd.DataFrame, name: str) -> IntArray:
    values = frame[name].to_numpy()
    if values.dtype.kind not in "iu":
        raise TypeError(f"X[{name!r}] must hold the clean integers, got dtype {values.dtype}")
    return np.asarray(values, dtype=np.int64)


# --- blocks --------------------------------------------------------------------------


@dataclass(frozen=True)
class MissingBlock:
    r"""A missingness block present in a given ``X`` (spec §13.6).

    Attributes
    ----------
    name : str
        One of `BLOCKS`.
    columns : tuple of str
        Its present columns, in ``X`` order; never empty.
    driver : str or None
        The clean column of its ``"MNAR"`` tilt (`MNAR_DRIVERS`); ``None`` for
        ``auxiliary``.
    direction : int or None
        The sign :math:`\sigma_b` of that tilt, -1 or +1 (`MNAR_DIRECTIONS`);
        ``None`` for ``auxiliary``.

    Examples
    --------
    >>> from insbench.missingness import missing_blocks
    >>> block = missing_blocks(["driver_age", "density", "region", "area"])[0]
    >>> block.name, block.columns, block.driver, block.direction, block.stream
    ('location', ('density', 'area'), 'area', -1, 'corruption/missing/location')
    """

    name: str
    columns: tuple[str, ...]
    driver: str | None
    direction: int | None

    @property
    def stream(self) -> str:
        """The name of the block's sample stream, ``corruption/missing/<name>``."""
        return f"corruption/missing/{self.name}"


def _block_of(column: object) -> str | None:
    """Return the block of a column: ``None`` for an anchor, ``ValueError`` for anything else."""
    if isinstance(column, str):
        if column in ANCHORS:
            return None
        if column in _BLOCK_OF:
            return _BLOCK_OF[column]
        if _AUX_COLUMN.fullmatch(column):
            return "auxiliary"
    raise ValueError(
        f"X has the column {column!r}, which is neither an anchor {ANCHORS} nor a column "
        "of a missingness block (the features of spec §4 and §12.3)"
    )


def missing_blocks(columns: Iterable[object]) -> tuple[MissingBlock, ...]:
    """Return the missingness blocks present in a set of columns, in block order.

    A block is present when at least one of its columns is; its columns are
    the present ones in the given (``X``) order. ``vehicle_model`` belongs to
    ``vehicle`` and ``postcode`` to ``location`` when present, and
    ``auxiliary`` holds every ``aux_*`` column.

    Parameters
    ----------
    columns : iterable of str
        The columns of ``X``, in order, for example ``X.columns``.

    Returns
    -------
    tuple of MissingBlock
        The present blocks, in the order of `BLOCKS`.

    Raises
    ------
    ValueError
        If a column is repeated, or is neither an anchor (`ANCHORS`) nor a
        column of a block.

    Examples
    --------
    >>> from insbench.missingness import missing_blocks
    >>> from insbench.portfolio import FEATURES
    >>> [block.name for block in missing_blocks([*FEATURES, "aux_01", "aux_02"])]
    ['licence', 'history', 'vehicle', 'location', 'auxiliary']
    >>> missing_blocks([*FEATURES, "postcode"])[3].columns
    ('density', 'area', 'postcode')
    """
    names = list(columns)
    if len(set(names)) != len(names):
        raise ValueError("X has repeated column names")
    present: dict[str, list[str]] = {name: [] for name in BLOCKS}
    for column in names:  # a loop over columns, not over policies
        block = _block_of(column)
        if block is not None:
            present[block].append(str(column))
    return tuple(
        MissingBlock(name, tuple(present[name]), MNAR_DRIVERS[name], MNAR_DIRECTIONS[name])
        for name in BLOCKS
        if present[name]
    )


def eligible_columns(columns: Iterable[object]) -> tuple[str, ...]:
    """Return the columns that may be missing: every column but the anchors, in ``X`` order.

    Parameters
    ----------
    columns : iterable of str
        The columns of ``X``, in order.

    Returns
    -------
    tuple of str
        The eligible columns of spec §13.6, in the given order.

    Raises
    ------
    ValueError
        As `missing_blocks`.

    Examples
    --------
    >>> from insbench.missingness import eligible_columns
    >>> eligible_columns(["driver_age", "licence_years", "region", "aux_01"])
    ('licence_years', 'aux_01')
    """
    names = list(columns)
    missing_blocks(names)  # validates
    return tuple(str(name) for name in names if name not in ANCHORS)


def missing_dtypes(columns: Iterable[object], rate: float) -> dict[str, str]:
    """Return the observed dtype of every eligible column: a function of the rate only.

    Parameters
    ----------
    columns : iterable of str
        The columns of ``X``, in order.
    rate : float
        The ``missing_rate`` :math:`p`, in ``[0, 0.5]``.

    Returns
    -------
    dict of str to str
        Eligible column (in the given order) to dtype name: ``"float64"`` for
        `INTEGER_COLUMNS` when ``rate > 0`` (``"int64"`` at 0), for
        ``density`` and for the ``aux_*`` columns; ``"category"`` for the
        categorical columns, which keep their clean categories and order.
        ``driver_age`` (int64) and ``region`` (categorical) are anchors and not
        listed.

    Raises
    ------
    TypeError
        If `rate` is not a real number.
    ValueError
        If `rate` is outside ``[0, 0.5]``, or as `missing_blocks`.

    Examples
    --------
    >>> from insbench.missingness import missing_dtypes
    >>> from insbench.portfolio import FEATURES
    >>> missing_dtypes(FEATURES, 0.1)  # doctest: +NORMALIZE_WHITESPACE
    {'licence_years': 'float64', 'bonus_malus': 'float64', 'vehicle_age': 'float64',
     'vehicle_power': 'float64', 'vehicle_brand': 'category', 'fuel': 'category',
     'density': 'float64', 'area': 'category'}
    >>> missing_dtypes(["driver_age", "bonus_malus"], 0.0)
    {'bonus_malus': 'int64'}
    """
    p = _check_rate(rate)
    dtypes: dict[str, str] = {}
    for column in eligible_columns(columns):
        if column in INTEGER_COLUMNS:
            dtypes[column] = "float64" if p > 0.0 else "int64"
        elif column in _CATEGORICAL_COLUMNS:
            dtypes[column] = "category"
        else:  # density and aux_*
            dtypes[column] = "float64"
    return dtypes


# --- the canonical population and its mid-ranks --------------------------------------


@dataclass(frozen=True, eq=False)
class PopulationTable:
    r"""The law of one variable under the canonical population and its centred mid-ranks.

    Build one with `population_table`, which caches one per variable. Arrays
    are read-only.

    Attributes
    ----------
    variable : str
        One of `POPULATION_VARIABLES`.
    support : tuple
        The support :math:`v_1, \dots, v_m` in the mid-rank order: ``int``
        values for ``driver_age`` (18..90), ``licence_years`` (0..72),
        ``bonus_malus`` (the distinct values of the table of spec §4.1,
        ascending) and ``vehicle_age`` (0..30); labels for ``area`` (``"A"``
        ... ``"F"``) and ``region`` (`MAR_REGION_ORDER`).
    pmf : numpy.ndarray
        float64, shape ``(m,)``: :math:`P_j`, computed from the formulas of
        spec §13.6, not rounded.
    midrank : numpy.ndarray
        float64, shape ``(m,)``: :math:`r(v_j) = (C_{j-1} + C_j)/C_m - 1`
        with the sequential cumulative sums :math:`C_0 = 0`,
        :math:`C_j = C_{j-1} + P_j`; non-decreasing, in :math:`(-1, 1)`, and
        :math:`\sum_j P_j\, r(v_j) = 0` up to rounding.

    Examples
    --------
    >>> from insbench.missingness import population_table
    >>> table = population_table("area")
    >>> table.support
    ('A', 'B', 'C', 'D', 'E', 'F')
    >>> [round(float(p), 4) for p in table.pmf]
    [0.1849, 0.2617, 0.1798, 0.2373, 0.1223, 0.0139]
    >>> [round(float(r), 4) for r in table.midrank]
    [-0.8151, -0.3684, 0.0732, 0.4903, 0.8499, 0.9861]
    """

    variable: str
    support: tuple[int, ...] | tuple[str, ...]
    pmf: FloatArray
    midrank: FloatArray


def _read_only(values: NDArray[Any]) -> NDArray[Any]:
    out = np.array(values, copy=True)
    out.setflags(write=False)
    return out


def _midranks(pmf: FloatArray) -> FloatArray:
    """Centred mid-ranks ``(C[j-1] + C[j]) / C[m] - 1`` of a pmf listed in the mid-rank order."""
    cumulative = np.cumsum(pmf)  # sequential: C_j = C_{j-1} + P_j
    previous = np.concatenate((np.zeros(1), cumulative[:-1]))
    return np.asarray((previous + cumulative) / cumulative[-1] - 1.0, dtype=np.float64)


def _age_pmf() -> FloatArray:
    """``P(A = 18 + j) = I_{(j+1)/73}(2, 3.2) - I_{j/73}(2, 3.2)``, ``j = 0..72``."""
    span = _AGE_MAX - _AGE_MIN + 1
    edges = np.arange(span + 1, dtype=np.float64) / span
    return np.asarray(np.diff(special.betainc(*_AGE_BETA, edges)), dtype=np.float64)


def _licence_pmf(age: FloatArray) -> FloatArray:
    """``P(L = l)``, ``l = 0..72``, from the age pmf and the delay ``floor(E)``, E ~ Exp(mean 3)."""
    span = age.size
    m = np.arange(span, dtype=np.float64)
    delay_pmf = np.exp(-m / _LICENCE_DELAY_MEAN) - np.exp(-(m + 1.0) / _LICENCE_DELAY_MEAN)
    delay = np.arange(span)[:, None] - np.arange(span)[None, :]  # j - l
    joint = np.where(delay >= 0, age[:, None] * delay_pmf[np.clip(delay, 0, span - 1)], 0.0)
    joint[:, 0] = age * np.exp(-m / _LICENCE_DELAY_MEAN)  # L = 0 iff floor(E) >= j
    return np.asarray(joint.sum(axis=0), dtype=np.float64)


def _bonus_malus_pmf(licence: FloatArray) -> tuple[IntArray, FloatArray]:
    """Return the support (distinct values of T, ascending) and the pmf of ``bonus_malus``."""
    # Lazy import: scipy.stats is needed only here, once per process (spec §13.6 names
    # scipy.stats.poisson.pmf), and would add about 0.1 s to `import insbench`.
    from scipy import stats

    table = _bonus_malus_table()
    years = np.arange(licence.size)
    rate = np.where(
        years < _BM_NOVICE_YEARS, _BM_CLAIM_RATE + _BM_NOVICE_EXTRA_RATE, _BM_CLAIM_RATE
    )
    claims = np.arange(_BM_MAX_CLAIMS + 1)
    claim_pmf = np.empty((years.size, claims.size), dtype=np.float64)
    claim_pmf[:, :-1] = stats.poisson.pmf(claims[None, :-1], rate[:, None])
    # Pr(Poisson >= 8) directly: 1 - sum_{k < 8} cancels to about 8 correct digits.
    claim_pmf[:, -1] = special.pdtrc(_BM_MAX_CLAIMS - 1, rate)
    levels = table[np.minimum(years, _BM_BONUS_YEARS)]  # T[min(13, l), k]
    support = np.unique(table)
    index = np.searchsorted(support, levels)
    inner = np.zeros((years.size, support.size), dtype=np.float64)
    for k in claims:  # a loop over the nine claim counts
        inner[years, index[:, k]] += claim_pmf[:, k]
    pmf = (licence[:, None] * inner).sum(axis=0)
    return np.asarray(support, dtype=np.int64), np.asarray(pmf, dtype=np.float64)


def _vehicle_age_pmf() -> FloatArray:
    """Return the pmf of ``vehicle_age``: differences of ``P_G(x) = gammainc(1.6, x / 4.5)``."""
    shape, scale = _VEHICLE_AGE_GAMMA
    x = np.arange(_VEHICLE_AGE_MAX + 1, dtype=np.float64) / scale
    cdf = special.gammainc(shape, x)
    return np.asarray(np.append(np.diff(cdf), special.gammaincc(shape, x[-1])), dtype=np.float64)


def _area_pmf(region: FloatArray) -> FloatArray:
    """``P(area = k)``: the normal mixture of log density over the regions, between the edges."""
    centre = np.log(np.array(_REGION_MEDIAN_DENSITY, dtype=np.float64))
    edges = np.log(np.array(_AREA_THRESHOLDS, dtype=np.float64))
    cdf = special.ndtr((edges[None, :] - centre[:, None]) / _DENSITY_LOG_SD)
    within = np.diff(cdf, axis=1, prepend=0.0, append=1.0)  # Phi(+inf) = 1, Phi(-inf) = 0
    return np.asarray((region[:, None] * within).sum(axis=0), dtype=np.float64)


def _region_positions() -> IntArray:
    """Return the code (position in ``R01..R20``) of each region of `MAR_REGION_ORDER`."""
    return category_codes("region", list(MAR_REGION_ORDER))


@functools.cache
def _tables() -> Mapping[str, PopulationTable]:
    """Every table of spec §13.6, built once per process."""
    age = _age_pmf()
    licence = _licence_pmf(age)
    bonus_malus_support, bonus_malus = _bonus_malus_pmf(licence)
    region = _region_probability()[_region_positions()]
    pmfs: dict[str, tuple[tuple[int, ...] | tuple[str, ...], FloatArray]] = {
        "driver_age": (tuple(range(_AGE_MIN, _AGE_MAX + 1)), age),
        "licence_years": (tuple(range(licence.size)), licence),
        "bonus_malus": (tuple(int(v) for v in bonus_malus_support), bonus_malus),
        "vehicle_age": (tuple(range(_VEHICLE_AGE_MAX + 1)), _vehicle_age_pmf()),
        "area": (CATEGORIES["area"], _area_pmf(_region_probability())),
        "region": (MAR_REGION_ORDER, region),
    }
    return MappingProxyType(
        {
            name: PopulationTable(name, support, _read_only(pmf), _read_only(_midranks(pmf)))
            for name, (support, pmf) in pmfs.items()
        }
    )


@functools.cache
def _lookups() -> Mapping[str, FloatArray]:
    """Mid-rank by integer index: ``A - 18``, ``l``, the bonus-malus value, ``v``, codes."""
    tables = _tables()
    bonus_malus = np.full(_BM_MAX + 1, np.nan)  # length 231, NaN outside the support
    bonus_malus[np.array(tables["bonus_malus"].support)] = tables["bonus_malus"].midrank
    region = np.empty(len(MAR_REGION_ORDER))
    region[_region_positions()] = tables["region"].midrank
    lookups = {
        "driver_age": tables["driver_age"].midrank,
        "licence_years": tables["licence_years"].midrank,
        "bonus_malus": bonus_malus,
        "vehicle_age": tables["vehicle_age"].midrank,
        "area": tables["area"].midrank,
        "region": region,
    }
    return MappingProxyType({name: _read_only(values) for name, values in lookups.items()})


def population_table(variable: str) -> PopulationTable:
    r"""Return the canonical-population table of a variable (spec §13.6).

    The canonical population :math:`\mathcal P` is the law of one policy's
    features and start day at ``covariate_drift`` 0 (spec §4); its marginals
    do not depend on ``dependence_strength``, ``full_year_share``,
    ``n_noise_features`` or the hc counts. The pmfs are exact sums over the
    discrete supports with ``scipy.special.betainc`` (driver age),
    ``exp`` (licence delay), ``scipy.stats.poisson.pmf`` and
    ``scipy.special.pdtrc`` (bonus-malus claims), ``gammainc`` and
    ``gammaincc`` (vehicle age) and ``ndtr`` (area), and are not rounded. The
    start day needs no table: :math:`s_\text{start}(k) = 1 - (2k + 1)/1826`.

    Parameters
    ----------
    variable : str
        One of `POPULATION_VARIABLES`.

    Returns
    -------
    PopulationTable
        The support in the mid-rank order, the pmf and the centred mid-ranks;
        the same object on every call.

    Raises
    ------
    ValueError
        If `variable` has no table.

    Examples
    --------
    >>> from insbench.missingness import population_table
    >>> table = population_table("bonus_malus")
    >>> table.support[:3], table.support[-1]
    ((50, 51, 54), 230)
    >>> abs(float(table.pmf @ table.midrank)) < 1e-15
    True
    """
    if variable not in POPULATION_VARIABLES:
        raise ValueError(
            f"no population table for {variable!r}; expected one of "
            f"{', '.join(POPULATION_VARIABLES)}"
        )
    return _tables()[variable]


def _lookup(variable: str, index: IntArray, offset: int = 0) -> FloatArray:
    """Return the mid-ranks at ``index`` (the clean value minus `offset`) of `variable`."""
    table = _lookups()[variable]
    inside = (index >= 0) & (index < table.size)
    inside[inside] = np.isfinite(table[index[inside]])  # bonus-malus: NaN between levels
    if not inside.all():
        bad = int(index[~inside][0]) + offset
        raise ValueError(
            f"X[{variable!r}] has the value {bad}, which is not in its clean support "
            "(the canonical population of spec §13.6)"
        )
    return np.asarray(table[index], dtype=np.float64)


def _driver_midranks(frame: pd.DataFrame, variable: str) -> FloatArray:
    """Return the mid-rank of every policy's clean value of a population variable."""
    if variable in ("area", "region"):
        return _lookup(variable, category_codes(variable, frame[variable]))
    offset = _AGE_MIN if variable == "driver_age" else 0
    return _lookup(variable, _integer_column(frame, variable) - offset, offset)


def _start_term(start_day: IntArray) -> FloatArray:
    """``s_start(k) = 1 - (2k + 1)/1826``: minus the mid-rank of the uniform start day."""
    return np.asarray(1.0 - (2 * start_day + 1) / N_START_DAYS, dtype=np.float64)


# --- probabilities, masks and the observed frame --------------------------------------


def _tilts(
    frame: pd.DataFrame,
    start_day: IntArray,
    mechanism: str,
    blocks: tuple[MissingBlock, ...],
) -> dict[str, FloatArray | None]:
    """``psi_b`` of every present block; ``None`` stands for ``psi = 1``."""
    if mechanism == "MCAR":
        return {block.name: None for block in blocks}
    if mechanism == "MAR":
        # Evaluated left to right in float64 (spec §13.6).
        r_age = _driver_midranks(frame, "driver_age")
        r_region = _driver_midranks(frame, "region")
        tilt = 1.0 + (r_age + r_region + _start_term(start_day)) / _MAR_TERMS
        return {block.name: tilt for block in blocks}
    tilts: dict[str, FloatArray | None] = {}
    for block in blocks:  # MNAR: the block's own clean driver
        if block.driver is None or block.direction is None:
            tilts[block.name] = None
        else:
            midrank = _driver_midranks(frame, block.driver)
            tilts[block.name] = 1.0 + MNAR_WEIGHT * block.direction * midrank
    return tilts


def _prepare(
    X: object,  # noqa: N803
    start_day: object,
    rate: object,
    mechanism: object,
) -> tuple[pd.DataFrame, IntArray, float, str, tuple[MissingBlock, ...]]:
    frame = _check_clean_frame(X)
    p = _check_rate(rate)
    name = _check_mechanism(mechanism)
    blocks = missing_blocks(frame.columns)
    days = _check_start_day(start_day, len(frame))
    return frame, days, p, name, blocks


def missing_probabilities(
    X: pd.DataFrame,  # noqa: N803
    start_day: ArrayLike,
    *,
    rate: float,
    mechanism: str,
) -> dict[str, FloatArray]:
    r"""Return the missingness probability :math:`\pi_{ib} = p\,\psi_b(i)` of every present block.

    One IEEE product per policy, with :math:`\psi` evaluated left to right in
    float64 as in the module docstring. Draws nothing.

    Parameters
    ----------
    X : pandas.DataFrame
        The **clean** features of the policies: the ten base features of
        `insbench.portfolio.FEATURES`, optionally ``vehicle_model``,
        ``postcode`` and ``aux_*`` columns, and nothing else. Only the anchors
        (``"MAR"``) or the block drivers (``"MNAR"``) are read.
    start_day : array-like of int
        The start day :math:`k_i` of every policy, in ``0 .. 1825``
        (`insbench.timeline.sample_start_days`).
    rate : float
        The ``missing_rate`` :math:`p`, in ``[0, 0.5]``.
    mechanism : str
        ``"MCAR"``, ``"MAR"`` or ``"MNAR"`` (`MISSING_MECHANISMS`).

    Returns
    -------
    dict of str to numpy.ndarray
        Present block (in block order, `missing_blocks`) to a float64 array
        of shape ``(n,)`` with values in ``[0, 1)``; ``p`` everywhere under
        ``"MCAR"`` and for ``auxiliary`` under ``"MNAR"``; the same values
        for every block under ``"MAR"``.

    Raises
    ------
    TypeError
        If `X` is not a DataFrame, an argument has the wrong type, or a read
        integer column does not hold integers.
    ValueError
        If `X` lacks a base feature or has a column outside the blocks, a read
        value lies outside its clean support, `start_day` has the wrong shape
        or range, `rate` is outside ``[0, 0.5]`` or `mechanism` is unknown.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.missingness import missing_probabilities
    >>> from insbench.portfolio import CATEGORIES
    >>> X = pd.DataFrame({
    ...     "driver_age": [18, 90], "licence_years": [0, 72], "bonus_malus": [50, 230],
    ...     "vehicle_age": [0, 30], "vehicle_power": [4, 15],
    ...     "vehicle_brand": pd.Categorical(["B01", "B12"], list(CATEGORIES["vehicle_brand"])),
    ...     "fuel": pd.Categorical(["petrol", "hybrid"], list(CATEGORIES["fuel"])),
    ...     "region": pd.Categorical(["R05", "R09"], list(CATEGORIES["region"])),
    ...     "density": [5000.0, 10.0],
    ...     "area": pd.Categorical(["E", "A"], list(CATEGORIES["area"]), ordered=True),
    ... })
    >>> start_day = [1825, 0]
    >>> pi = missing_probabilities(X, start_day, rate=0.1, mechanism="MNAR")
    >>> [round(float(v), 4) for v in pi["history"]]  # a malus misses more
    [0.0711, 0.18]
    >>> mar = missing_probabilities(X, start_day, rate=0.1, mechanism="MAR")
    >>> [round(float(v), 4) for v in mar["licence"]]  # old, rural, early: more gaps
    [0.002, 0.1988]
    """
    frame, days, p, name, blocks = _prepare(X, start_day, rate, mechanism)
    n = len(frame)
    return {
        block: np.full(n, p) if tilt is None else np.asarray(p * tilt, dtype=np.float64)
        for block, tilt in _tilts(frame, days, name, blocks).items()
    }


def missing_masks(
    X: pd.DataFrame,  # noqa: N803
    start_day: ArrayLike,
    *,
    rate: float,
    mechanism: str,
    seed: int,
) -> dict[str, BoolArray]:
    r"""Draw the missingness mask :math:`M_{ib} = \mathbb 1[U_{ib} < \pi_{ib}]` of every block.

    For each present block, in block order, the sample stream
    ``corruption/missing/<block>`` is created and makes one ``random(n)``
    draw; :math:`\pi` is `missing_probabilities`. At ``rate`` 0 no stream is
    created and the result is empty. The masks are prefix-stable in ``n``,
    nested across ``rate`` for a fixed mechanism, and the three mechanisms
    share the same uniforms.

    Parameters
    ----------
    X : pandas.DataFrame
        The **clean** features, as in `missing_probabilities`.
    start_day : array-like of int
        The start days :math:`k_i`, in ``0 .. 1825``.
    rate : float
        The ``missing_rate`` :math:`p`, in ``[0, 0.5]``.
    mechanism : str
        ``"MCAR"``, ``"MAR"`` or ``"MNAR"``.
    seed : int
        The sample seed, in ``[0, 2**128)``.

    Returns
    -------
    dict of str to numpy.ndarray
        Present block (in block order) to a read-only bool array of shape
        ``(n,)``: True where every present column of the block is missing in
        the policy's record. Empty when ``rate`` is 0.

    Raises
    ------
    TypeError
        As `missing_probabilities`, or if `seed` is not an integer.
    ValueError
        As `missing_probabilities`, or if `seed` is out of range.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.missingness import missing_masks
    >>> from insbench.portfolio import sample_features
    >>> from insbench.rng import sample_stream
    >>> X = sample_features(
    ...     lambda name: sample_stream(1, "features", name), 2000, dependence_strength=1.0
    ... )
    >>> start_day = np.zeros(2000, dtype=np.int64)
    >>> low = missing_masks(X, start_day, rate=0.05, mechanism="MCAR", seed=3)
    >>> high = missing_masks(X, start_day, rate=0.2, mechanism="MCAR", seed=3)
    >>> bool((low["vehicle"] <= high["vehicle"]).all())  # nested across the rate
    True
    >>> missing_masks(X, start_day, rate=0.0, mechanism="MNAR", seed=3)
    {}
    """
    frame, days, p, name, blocks = _prepare(X, start_day, rate, mechanism)
    seed = check_seed(seed)
    if p == 0.0:
        return {}
    tilts = _tilts(frame, days, name, blocks)  # validates the drivers before any draw
    n = len(frame)
    masks: dict[str, BoolArray] = {}
    for block in blocks:  # creation order: the block order of spec §13.2
        uniform = sample_stream(seed, "corruption", "missing", block.name).random(n)
        tilt = tilts[block.name]
        mask = uniform < p if tilt is None else uniform < p * tilt
        mask.setflags(write=False)
        masks[block.name] = mask
    return masks


def _check_masks(
    masks: object, blocks: tuple[MissingBlock, ...], n: int, rate: float
) -> dict[str, BoolArray]:
    if not isinstance(masks, Mapping):
        raise TypeError(f"masks must be a mapping of block to mask, got {type(masks).__name__}")
    expected = [block.name for block in blocks] if rate > 0.0 else []
    if sorted(masks) != sorted(expected):
        raise ValueError(
            f"masks must have exactly the blocks {expected} at rate {rate}, got {list(masks)}"
        )
    checked: dict[str, BoolArray] = {}
    for name in expected:
        mask = np.asarray(masks[name])
        if mask.dtype != np.bool_:
            raise TypeError(f"masks[{name!r}] must be a bool array, got dtype {mask.dtype}")
        if mask.shape != (n,):
            raise ValueError(f"masks[{name!r}] must have shape ({n},), got {mask.shape}")
        checked[name] = mask
    return checked


def _masked_column(values: pd.Series, column: str, mask: BoolArray) -> Any:
    """Return the observed column, or ``None`` when it does not change (spec §13.6 dtypes)."""
    dtype = values.dtype
    if column in INTEGER_COLUMNS:  # float64 at rate > 0, even without a missing value
        array = values.to_numpy()
        if array.dtype.kind not in "iuf":
            raise TypeError(f"X[{column!r}] must be numeric, got dtype {dtype}")
        return np.where(mask, np.nan, array.astype(np.float64))
    if not mask.any():
        return None
    if isinstance(dtype, pd.CategoricalDtype):
        codes = np.where(mask, -1, values.cat.codes.to_numpy())
        return pd.Categorical.from_codes(codes, dtype=dtype)
    array = values.to_numpy()
    if array.dtype != np.float64:
        raise TypeError(f"X[{column!r}] must be float64 or categorical, got dtype {dtype}")
    return np.where(mask, np.nan, array)


def apply_missing(
    X: pd.DataFrame,  # noqa: N803
    masks: Mapping[str, ArrayLike],
    *,
    rate: float,
) -> pd.DataFrame:
    """Return ``X`` with the masked cells set to missing and the dtypes of `missing_dtypes`.

    A shallow copy (``X.copy(deep=False)``) that replaces only the changed
    columns: at ``rate > 0`` every column of `INTEGER_COLUMNS` becomes float64
    (``numpy.where(mask, nan, values.astype(float64))``, never pandas'
    upcasting), a categorical column with a masked cell gets NaN (code -1) in
    its clean dtype, and a float64 column with a masked cell gets NaN. Every
    other column, the anchors included, is the column of `X`, which is not
    modified.

    Parameters
    ----------
    X : pandas.DataFrame
        The features to mask, with the columns and dtypes of the clean
        features: the clean ``X`` or the ``X`` after the input errors.
    masks : mapping of str to array-like of bool
        Block to mask of shape ``(n,)``, as returned by `missing_masks` for
        the same rate: exactly the present blocks of `X` when ``rate > 0``,
        empty at ``rate`` 0.
    rate : float
        The ``missing_rate``, in ``[0, 0.5]``; it alone decides the dtypes.

    Returns
    -------
    pandas.DataFrame
        The observed features; at ``rate`` 0 a shallow copy of `X` with the
        same values and dtypes.

    Raises
    ------
    TypeError
        If `X` is not a DataFrame, `masks` is not a mapping of bool arrays, or
        an eligible column has an unexpected dtype.
    ValueError
        If `X` has a column outside the blocks, `rate` is outside
        ``[0, 0.5]``, or `masks` does not have the present blocks or the
        shape ``(n,)``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench.missingness import apply_missing
    >>> X = pd.DataFrame({
    ...     "driver_age": [30, 40, 50],
    ...     "licence_years": [10, 20, 30],
    ...     "fuel": pd.Categorical(["petrol", "diesel", "hybrid"]),
    ... })
    >>> masks = {"licence": np.array([False, True, False]),
    ...          "vehicle": np.array([True, False, False])}
    >>> observed = apply_missing(X, masks, rate=0.2)
    >>> observed["licence_years"].tolist(), observed["fuel"].isna().tolist()
    ([10.0, nan, 30.0], [True, False, False])
    >>> observed.dtypes.astype(str).tolist()
    ['int64', 'float64', 'category']
    """
    frame = _check_frame(X)
    p = _check_rate(rate)
    blocks = missing_blocks(frame.columns)
    checked = _check_masks(masks, blocks, len(frame), p)
    out = frame.copy(deep=False)
    for block in blocks if p > 0.0 else ():
        for column in block.columns:
            values = _masked_column(frame[column], column, checked[block.name])
            if values is not None:
                out[column] = values
    return out
