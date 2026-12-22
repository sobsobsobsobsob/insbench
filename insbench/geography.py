r"""Postcodes: the geometry of the country and the postcode sampler (spec §12.5).

The geometry is a pure function of ``n_postcodes`` (called :math:`n` here,
200 to 5000), the same in every world (D-020), built once per :math:`n` and
cached (`geometry`). Everything except the size thresholds is integer
arithmetic plus a fixed search order, so it is exact on every platform. The
search order is part of the data definition: changing it changes level-3
data.

1. **Country.** The integer lattice cells :math:`(a, b)` sorted by
   :math:`(a^2 + b^2, -b, a)` (distance first, then north first, then west
   first; the *country order*); the country is the first :math:`n` cells, a
   digital disc. Cell :math:`(a, b)` is a postcode with ``col`` :math:`= a`,
   ``row`` :math:`= b` and centre :math:`(a h, b h)`, :math:`h = 1 /
   \sqrt n`, in units of :math:`\sqrt{\text{country area}}`. Neighbours share
   an edge (rook).
2. **Region quotas.** :math:`n_r` is the largest-remainder apportionment of
   :math:`n p_r`, with :math:`p_r \propto r^{-0.8}` the region probabilities
   of spec §4; ties go to the smaller :math:`r` (`region_quotas`).
3. **Partition** by recursive bisection with connectivity-checked cuts:
   ``split(cells, regions)`` tries the split points of the region list, most
   balanced first, and for each eight orderings of the cells; it takes the
   first cut whose two parts are both 4-connected and recurses on both.
4. **Urban rank.** Within a region of :math:`m` cells, the rank
   :math:`k = 1..m` orders the cells by their exact integer distance
   :math:`(m a - A)^2 + (m b - B)^2` to the centroid (:math:`A`, :math:`B`
   the sums of the coordinates), then by country order; :math:`k = 1` is the
   capital, the most urban postcode, and :math:`j = m - k` runs from rural
   (0) to urban.
5. **Sizes and thresholds.** :math:`s_j = \exp(\kappa_s \Phi^{-1}((j +
   \tfrac12)/m))` with the size tilt :math:`\kappa_s = 0.5`; :math:`S_j =
   \sum_{i \le j} s_i`, :math:`\pi_{r,j} = s_j / S_{m-1}` and :math:`t_{r,j}
   = \Phi^{-1}(S_j / S_{m-1})` for :math:`j = 0..m-2`.
6. **Labels.** ``"P%05d"``, numbered :math:`1..n` region by region (R01
   first) and, within a region, by urban rank (capital first).

The sampler (`sample_postcodes`) is a Gaussian copula: with the policy's
actual region :math:`r`, the latent standard normal :math:`Z` of its density
draw (:math:`\log D = m_{\tilde r} + 1.1 Z`, spec §4) and its own normal
:math:`\varepsilon`, it compares :math:`U^* = \rho_c Z + \sqrt{1 -
\rho_c^2}\, \varepsilon` (:math:`\rho_c = 0.95`) with the thresholds of the
region. So :math:`\Pr(\text{postcode} \mid r) = \pi` exactly, urban
postcodes hold the dense policies, and the postcode always lies in the
policy's region. Under ``dependence_strength`` :math:`d < 1` a policy uses
its own :math:`Z` with probability :math:`d` and otherwise a ghost
:math:`Z'`, the density position of an independent policy (the sixth
coupling, D-055 and D-095).

This module imports nothing from the rest of the package except
`insbench.rng`, so that `insbench.portfolio` can import it. It repeats the
region labels and probabilities of `insbench.portfolio` (`REGIONS`,
`REGION_EXPONENT`); ``tests/test_geography.py`` checks that they agree.
"""

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage
from scipy.special import ndtri

from insbench.rng import sample_stream, world_stream

__all__ = [
    "COPULA_CORRELATION",
    "COUPLING_STREAM",
    "GHOST_STREAM",
    "MAX_POSTCODES",
    "MIN_POSTCODES",
    "POSTCODE_STREAM",
    "REGIONS",
    "REGION_EXPONENT",
    "SIZE_TILT",
    "Geometry",
    "check_n_postcodes",
    "draw_postcodes",
    "geometry",
    "postcode_categorical",
    "postcode_codes",
    "postcode_dag_entry",
    "postcode_table",
    "reference_postcodes",
    "region_quotas",
    "sample_postcodes",
]

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]

StreamFactory: TypeAlias = Callable[[str], np.random.Generator]
"""Maps a sub-stream name to its generator, as `insbench.portfolio.StreamFactory`."""

MIN_POSTCODES: Final[int] = 200
"""Smallest valid ``n_postcodes`` (R20 then has at least 4 postcodes; spec §12.5)."""

MAX_POSTCODES: Final[int] = 5000
"""Largest valid ``n_postcodes``."""

REGIONS: Final[tuple[str, ...]] = tuple(f"R{i:02d}" for i in range(1, 21))
"""The region labels R01 to R20, as ``insbench.portfolio.CATEGORIES["region"]``."""

REGION_EXPONENT: Final[float] = -0.8
r"""Exponent of the region probabilities :math:`p_r \propto r^{-0.8}` (spec §4)."""

SIZE_TILT: Final[float] = 0.5
r"""Size tilt :math:`\kappa_s` of the postcodes *(prov.)*: urban postcodes are larger."""

COPULA_CORRELATION: Final[float] = 0.95
r"""Correlation :math:`\rho_c` of the postcode copula *(prov.)*."""

# sqrt(1 - rho^2), computed once as a Python float and written rho * rho (spec §12.5).
_COPULA_RESIDUAL: Final[float] = math.sqrt(1.0 - COPULA_CORRELATION * COPULA_CORRELATION)

POSTCODE_STREAM: Final[str] = "postcode"
"""Sub-stream of the copula noise: ``features/postcode`` (portfolio), ``ref/postcode`` (R)."""

COUPLING_STREAM: Final[str] = "couple_postcode"
"""Sub-stream of the coupling indicators, ``features/couple_postcode`` (only ``0 < d < 1``)."""

GHOST_STREAM: Final[str] = "ghost_density"
"""Sub-stream of the ghost density positions, ``features/ghost_density`` (only ``d < 1``)."""

_LABEL_FORMAT: Final = "P{:05d}"


# --- validation ----------------------------------------------------------------------


def check_n_postcodes(value: object, name: str = "n_postcodes") -> int:
    """Validate a number of postcodes and return it as a Python ``int``.

    Parameters
    ----------
    value : object
        Candidate number: a Python or numpy integer, or a float with an
        integral value (``2e3``), as for the integer knobs (spec §12.1).
        ``bool`` is rejected.
    name : str, default "n_postcodes"
        Argument name used in error messages.

    Returns
    -------
    int
        The number, from `MIN_POSTCODES` to `MAX_POSTCODES`. The knob's "off"
        value 0 is not a valid number here.

    Raises
    ------
    TypeError
        If `value` is not a real number.
    ValueError
        If `value` is not finite, not integral, or outside 200 to 5000.

    Examples
    --------
    >>> from insbench.geography import check_n_postcodes
    >>> check_n_postcodes(2e3)
    2000
    >>> check_n_postcodes(0)
    Traceback (most recent call last):
        ...
    ValueError: n_postcodes must be an integer from 200 to 5000, got 0
    """
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"{name} must be an integer, got {value!r} ({type(value).__name__})")
    if isinstance(value, int | np.integer):
        number = int(value)
    else:
        real = float(value)
        if not math.isfinite(real) or not real.is_integer():
            raise ValueError(f"{name} must be an integer, got {value!r}")
        number = int(real)
    if not MIN_POSTCODES <= number <= MAX_POSTCODES:
        raise ValueError(
            f"{name} must be an integer from {MIN_POSTCODES} to {MAX_POSTCODES}, got {value!r}"
        )
    return number


def _check_dependence(value: object) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"dependence_strength must be a real number, got {type(value).__name__}")
    d = float(value)
    if not 0.0 <= d <= 1.0:  # also rejects NaN
        raise ValueError(f"dependence_strength must be in [0, 1], got {value!r}")
    return d


def _draw(values: Any, n: int, name: str) -> Any:
    """Check that a stream delivered one draw of length n."""
    if np.shape(values) != (n,):
        raise ValueError(f"stream {name!r} returned shape {np.shape(values)}, expected ({n},)")
    return values


# --- geometry ------------------------------------------------------------------------


def _region_probability() -> FloatArray:
    """``p_r``, computed with the operations of `insbench.portfolio` (spec §4)."""
    rank = np.arange(1, len(REGIONS) + 1, dtype=np.float64)
    weight = rank**REGION_EXPONENT
    return np.asarray(weight / weight.sum(), dtype=np.float64)


def _apportion(n: int) -> IntArray:
    """Largest-remainder apportionment of ``n * p_r``; ties to the smaller region."""
    share = n * _region_probability()
    quotas = np.floor(share).astype(np.int64)
    remainder = share - quotas
    extra = n - int(quotas.sum())
    # Largest remainder first, then the smaller region (lexsort sorts by the last key).
    order = np.lexsort((np.arange(len(REGIONS)), -remainder))
    quotas[order[:extra]] += 1
    return quotas


def region_quotas(n_postcodes: int) -> tuple[int, ...]:
    r"""Return the number of postcodes of each region (spec §12.5, step 2).

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes, 200 to 5000 (`check_n_postcodes`).

    Returns
    -------
    tuple of int
        :math:`n_r` for R01 to R20: :math:`\lfloor n p_r \rfloor` plus one for
        the largest remainders of :math:`n p_r`, ties to the smaller region.
        They sum to `n_postcodes`, so the expected number of policies per
        postcode is the same in every region before the size tilt.

    Examples
    --------
    >>> from insbench.geography import region_quotas
    >>> quotas = region_quotas(2000)
    >>> quotas[0], quotas[-1], sum(quotas)
    (425, 39, 2000)
    """
    return tuple(geometry(n_postcodes).quotas)


def _country(n: int) -> tuple[IntArray, IntArray]:
    """Return the first ``n`` lattice cells in country order: ``(a^2 + b^2, -b, a)``."""
    # Every cell with a^2 + b^2 <= half^2 lies in the box, and that disc holds more than n
    # cells (pi * half^2 > n), so the first n cells in country order all lie in the box.
    half = math.isqrt(n) + 2
    side = np.arange(-half, half + 1, dtype=np.int64)
    a = np.repeat(side, side.size)
    b = np.tile(side, side.size)
    order = np.lexsort((a, -b, a * a + b * b))[:n]
    return np.ascontiguousarray(a[order]), np.ascontiguousarray(b[order])


def _connected(a: IntArray, b: IntArray) -> bool:
    """Whether the cells form one 4-connected set (``ndimage.label``, cross structure)."""
    low_a, low_b = int(np.min(a)), int(np.min(b))
    mask = np.zeros((int(np.max(a)) - low_a + 1, int(np.max(b)) - low_b + 1), dtype=np.bool_)
    mask[a - low_a, b - low_b] = True
    _, count = ndimage.label(mask)
    return int(count) == 1


def _orderings(a: IntArray, b: IntArray) -> list[NDArray[np.intp]]:
    """Return the eight cell orderings of a cut, in the order they are tried (spec §12.5, step 3).

    O1 sorts by ``(a, -b)``, O2 by ``(a, b)``, O3 by ``(-b, a)``, O4 by ``(-b, -a)``.
    A box at least as wide as it is tall uses O1, O2, O3, O4, otherwise O3, O4, O1,
    O2; then the same four lists reversed.
    """
    first = [np.lexsort((-b, a)), np.lexsort((b, a))]  # O1, O2: cuts across the a axis
    second = [np.lexsort((a, -b)), np.lexsort((-a, -b))]  # O3, O4: cuts across the b axis
    wide = int(np.max(a)) - int(np.min(a)) >= int(np.max(b)) - int(np.min(b))
    base = first + second if wide else second + first
    return base + [order[::-1] for order in base]


def _split(
    cells: IntArray,
    regions: list[int],
    quotas: IntArray,
    a: IntArray,
    b: IntArray,
    out: IntArray,
) -> None:
    """Assign `cells` (indices in country order) to `regions`, recursively."""
    if len(regions) == 1:
        out[cells] = regions[0]
        return
    cumulative = np.cumsum(quotas[regions]).tolist()
    total = cumulative[-1]
    points = sorted(range(len(regions) - 1), key=lambda j: (abs(2 * cumulative[j] - total), j))
    part_a, part_b = a[cells], b[cells]
    orderings = _orderings(part_a, part_b)
    for j in points:  # a loop over split points and orderings, not over postcodes
        size = cumulative[j]
        for order in orderings:
            first, second = cells[order[:size]], cells[order[size:]]
            if _connected(a[first], b[first]) and _connected(a[second], b[second]):
                _split(first, regions[: j + 1], quotas, a, b, out)
                _split(second, regions[j + 1 :], quotas, a, b, out)
                return
    names = ", ".join(REGIONS[r] for r in regions)
    raise RuntimeError(f"no connected partition of {len(cells)} cells into the regions {names}")


@dataclass(frozen=True, eq=False)
class Geometry:
    r"""The postcodes of a country of ``n_postcodes`` cells, in label order.

    Build one with `geometry`; all arrays are read-only and indexed by the
    postcode code, the position of the label in `labels`.

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes :math:`n`.
    spacing : float
        :math:`h = 1 / \sqrt n` (``1.0 / math.sqrt(n)``), the side of a cell
        in units of :math:`\sqrt{\text{country area}}`.
    labels : tuple of str
        ``"P00001"`` to ``"P%05d" % n``: the category list of ``postcode``.
    region : numpy.ndarray
        int64 region code (0 for R01 to 19 for R20) of every postcode.
    col, row : numpy.ndarray
        int64 lattice coordinates :math:`a` (east) and :math:`b` (north).
    rank : numpy.ndarray
        int64 urban rank :math:`k = 1..n_r` within the region (1 for the
        capital).
    probability : numpy.ndarray
        float64 :math:`\Pr(\text{postcode} \mid \text{region}) = \pi_{r,j}`,
        :math:`j = n_r - k`; it sums to 1 over each region.
    quotas : tuple of int
        :math:`n_r` for the 20 regions.
    offsets : tuple of int
        21 numbers: the codes of region :math:`r` are ``offsets[r]`` to
        ``offsets[r + 1] - 1``, capital first.
    thresholds : tuple of numpy.ndarray
        For each region the increasing thresholds :math:`t_{r,j}`, :math:`j
        = 0..n_r - 2`, of the copula.
    origin : tuple of int
        :math:`(\min a, \min b)`.
    extent : tuple of int
        The bounding box :math:`(K_a, K_b)`: :math:`K_a = \max a - \min a +
        1`, likewise :math:`K_b`.

    Examples
    --------
    >>> from insbench.geography import geometry
    >>> geo = geometry(250)
    >>> geo.labels[0], geo.labels[-1], geo.extent
    ('P00001', 'P00250', (17, 18))
    >>> geo.quotas[0], geo.offsets[:3]  # R01 holds the codes 0 to 52, R02 53 to 82
    (53, (0, 53, 83))
    >>> int(geo.region[53]), int(geo.rank[53])  # the capital of R02
    (1, 1)
    """

    n_postcodes: int
    spacing: float
    labels: tuple[str, ...]
    region: IntArray
    col: IntArray
    row: IntArray
    rank: IntArray
    probability: FloatArray
    quotas: tuple[int, ...]
    offsets: tuple[int, ...]
    thresholds: tuple[FloatArray, ...]
    origin: tuple[int, int]
    extent: tuple[int, int]


def _read_only(values: Any, dtype: Any) -> Any:
    array = np.array(values, dtype=dtype)
    array.setflags(write=False)
    return array


def _sizes(m: int) -> tuple[FloatArray, FloatArray]:
    r"""Shares :math:`\pi_{r,j}` (``j = 0..m-1``) and thresholds :math:`t_{r,j}` (``0..m-2``)."""
    position = (np.arange(m, dtype=np.float64) + 0.5) / m
    size = np.exp(SIZE_TILT * ndtri(position))
    cumulative = np.cumsum(size)
    total = cumulative[-1]
    return (
        np.asarray(size / total, dtype=np.float64),
        np.asarray(ndtri(cumulative[:-1] / total), dtype=np.float64),
    )


def _build_geometry(n: int) -> Geometry:
    """Build the geometry of `n` postcodes (no validation, no cache).

    Raises
    ------
    RuntimeError
        If a region gets no postcode or the bisection finds no connected cut;
        neither happens for `n` from 200 to 5000.
    """
    a, b = _country(n)
    quotas = _apportion(n)
    if int(np.min(quotas)) < 1:
        raise RuntimeError(f"a region gets no postcode at n_postcodes = {n}")
    assignment = np.full(n, -1, dtype=np.int64)
    _split(np.arange(n, dtype=np.int64), list(range(len(REGIONS))), quotas, a, b, assignment)

    cells, ranks, probabilities, thresholds = [], [], [], []
    for r in range(len(REGIONS)):  # a loop over regions
        members = np.flatnonzero(assignment == r)  # in country order
        m = members.size
        ma, mb = a[members], b[members]
        dx = m * ma - int(ma.sum())
        dy = m * mb - int(mb.sum())
        distance = dx * dx + dy * dy  # exact in int64: |m a - A| <= 2 m max|a| < 10**5
        by_rank = members[np.lexsort((members, distance))]  # distance, then country order
        cells.append(by_rank)
        ranks.append(np.arange(1, m + 1, dtype=np.int64))
        share, cut = _sizes(m)
        probabilities.append(share[::-1])  # rank k has the rural-to-urban index j = m - k
        thresholds.append(_read_only(cut, np.float64))
    order = np.concatenate(cells)
    col, row = a[order], b[order]
    offsets = np.concatenate(([0], np.cumsum(quotas))).tolist()
    low_a, low_b = int(np.min(col)), int(np.min(row))
    return Geometry(
        n_postcodes=n,
        spacing=1.0 / math.sqrt(n),
        labels=tuple(_LABEL_FORMAT.format(number) for number in range(1, n + 1)),
        region=_read_only(assignment[order], np.int64),
        col=_read_only(col, np.int64),
        row=_read_only(row, np.int64),
        rank=_read_only(np.concatenate(ranks), np.int64),
        probability=_read_only(np.concatenate(probabilities), np.float64),
        quotas=tuple(int(q) for q in quotas),
        offsets=tuple(int(offset) for offset in offsets),
        thresholds=tuple(thresholds),
        origin=(low_a, low_b),
        extent=(int(np.max(col)) - low_a + 1, int(np.max(row)) - low_b + 1),
    )


@functools.lru_cache(maxsize=16)
def _cached_geometry(n: int) -> Geometry:
    return _build_geometry(n)


def geometry(n_postcodes: int) -> Geometry:
    """Return the geometry of `n_postcodes` postcodes (cached).

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes, 200 to 5000 (`check_n_postcodes`).

    Returns
    -------
    Geometry
        The same object for the same number (an LRU cache of 16 entries);
        its arrays are read-only.

    Raises
    ------
    TypeError
        If `n_postcodes` is not a number.
    ValueError
        If `n_postcodes` is not an integer from 200 to 5000.

    Examples
    --------
    >>> from insbench.geography import geometry
    >>> geo = geometry(2000)
    >>> geo.extent, geo.quotas[:2], round(geo.spacing, 6)
    ((51, 51), (425, 244), 0.022361)
    >>> geometry(2000.0) is geo
    True
    """
    return _cached_geometry(check_n_postcodes(n_postcodes))


# --- public table --------------------------------------------------------------------


def postcode_table(n_postcodes: int) -> pd.DataFrame:
    """Return the postcodes of a country: labels, regions and coordinates (spec §12.5).

    The geometry is a pure function of `n_postcodes`, the same in every world
    and on every platform. Coordinates are never columns of ``X``: a model
    that sees a ``postcode`` column finds `n_postcodes` as the length of its
    category list and rebuilds the table with this function. Two postcodes
    are neighbours when ``|col - col'| + |row - row'| == 1``.

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes, an integer from 200 to 5000 (a float with an
        integral value is accepted, as for the knob).

    Returns
    -------
    pandas.DataFrame
        A new frame on every call, one row per label in label order, with a
        ``RangeIndex`` and the columns:

        * ``postcode``: categorical (unordered) with all `n_postcodes` labels
          ``"P00001"``, ... as categories, numbered region by region (R01
          first) and, within a region, by urban rank (capital first);
        * ``region``: categorical with the categories R01 to R20;
        * ``x``, ``y``: float64 centre of the cell (east, north) in units of
          the square root of the country area, which is 1;
        * ``col``, ``row``: int64 lattice coordinates, ``x = col * h`` and
          ``y = row * h`` with ``h = 1 / sqrt(n_postcodes)``.

    Raises
    ------
    TypeError
        If `n_postcodes` is not a number.
    ValueError
        If `n_postcodes` is not an integer from 200 to 5000; 0, the knob value
        for no postcodes, is refused too.

    Examples
    --------
    >>> from insbench import postcode_table
    >>> table = postcode_table(200)
    >>> table.shape, list(table.columns)
    ((200, 6), ['postcode', 'region', 'x', 'y', 'col', 'row'])
    >>> table.loc[0, "postcode"], table.loc[0, "region"], int(table.loc[0, "col"])
    ('P00001', 'R01', -3)
    >>> int((table["region"] == "R20").sum())  # postcodes of the last region
    4

    The labels of the ``postcode`` column of a task are those of the table for
    the same number of postcodes, so a merge adds the coordinates:

    >>> from insbench import make_task
    >>> data = make_task(0, n_policies=1_000, overrides={"n_postcodes": 200}).data
    >>> located = data.X.merge(table[["postcode", "x", "y"]], on="postcode", how="left")
    >>> located.shape, bool(located[["x", "y"]].notna().all(axis=None))
    ((1000, 13), True)
    """
    geo = geometry(n_postcodes)
    labels = list(geo.labels)
    codes = np.arange(geo.n_postcodes, dtype=np.int64)
    col = np.array(geo.col, dtype=np.int64)
    row = np.array(geo.row, dtype=np.int64)
    return pd.DataFrame(
        {
            "postcode": pd.Categorical.from_codes(codes, categories=labels),
            "region": pd.Categorical.from_codes(geo.region, categories=list(REGIONS)),
            "x": col.astype(np.float64) * geo.spacing,
            "y": row.astype(np.float64) * geo.spacing,
            "col": col,
            "row": row,
        }
    )


def postcode_categorical(codes: ArrayLike, n_postcodes: int) -> Any:
    """Return the ``postcode`` column of postcode codes.

    Parameters
    ----------
    codes : array-like
        Integer codes from 0 to ``n_postcodes - 1``, positions in the label
        list (the output of `sample_postcodes`).
    n_postcodes : int
        Number of postcodes, 200 to 5000.

    Returns
    -------
    pandas.Categorical
        Unordered, with all `n_postcodes` labels as categories in label order.
        pandas chooses the dtype of the codes; no code may depend on it.

    Raises
    ------
    ValueError
        If a code is not an integer from 0 to ``n_postcodes - 1``.

    Examples
    --------
    >>> from insbench.geography import postcode_categorical
    >>> column = postcode_categorical([0, 199], 200)
    >>> list(column), len(column.categories)
    (['P00001', 'P00200'], 200)
    """
    geo = geometry(n_postcodes)
    values = np.asarray(codes)
    if values.ndim != 1 or (values.size and values.dtype.kind not in "iu"):
        raise ValueError("postcode codes must be a one-dimensional array of integers")
    if values.size and (int(np.min(values)) < 0 or int(np.max(values)) >= geo.n_postcodes):
        raise ValueError(f"postcode codes must lie in [0, {geo.n_postcodes - 1}]")
    return pd.Categorical.from_codes(values.astype(np.int64), categories=list(geo.labels))


def postcode_codes(values: Any, n_postcodes: int) -> IntArray:
    """Return the position of each postcode in the label list of `n_postcodes`.

    This is how a world validates the ``postcode`` column of ``X`` against
    the labels of its ``n_postcodes`` (spec §12.5, "Validation").

    Parameters
    ----------
    values : array-like
        A pandas categorical (``Series`` or ``Categorical``) or an array of
        labels. A categorical whose categories are the labels of
        `n_postcodes` in label order is read through its codes.
    n_postcodes : int
        Number of postcodes, 200 to 5000.

    Returns
    -------
    numpy.ndarray
        int64 codes from 0 to ``n_postcodes - 1``.

    Raises
    ------
    ValueError
        If `values` is not one-dimensional, or a value is missing or not one
        of the labels.

    Examples
    --------
    >>> from insbench.geography import postcode_codes
    >>> postcode_codes(["P00002", "P00200"], 200)
    array([  1, 199])
    """
    geo = geometry(n_postcodes)
    data = values.array if isinstance(values, pd.Series) else values
    if (
        isinstance(data, pd.Categorical)
        and len(data.categories) == geo.n_postcodes
        and (tuple(data.categories) == geo.labels)
    ):
        codes = np.asarray(data.codes, dtype=np.int64)
        labels = None
    else:
        labels = np.asarray(data, dtype=object)
        if labels.ndim != 1:
            raise ValueError(f"postcodes must be one-dimensional, got shape {labels.shape}")
        # The indexer returns -1 for values outside the labels and for missing values.
        index = pd.Index(list(geo.labels), dtype=object)
        codes = np.asarray(index.get_indexer(labels), dtype=np.int64)
    if codes.size and int(np.min(codes)) < 0:
        source = np.asarray(data, dtype=object) if labels is None else labels
        bad = source[codes < 0][0]
        if pd.isna(bad):
            raise ValueError("'postcode' has a missing value")
        raise ValueError(
            f"'postcode' has a value outside the labels of n_postcodes = {geo.n_postcodes}: "
            f"{bad!r}; expected one of {geo.labels[0]} to {geo.labels[-1]}"
        )
    return codes


def postcode_dag_entry(n_postcodes: int) -> dict[str, Any]:
    """Describe the ``postcode`` feature for the card's feature DAG (spec §12.11).

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes, 200 to 5000.

    Returns
    -------
    dict
        JSON-ready, a new object on every call, with the keys of the other
        categorical entries of `insbench.portfolio.feature_dag`: ``dtype``
        (``"categorical"``), ``categories`` (the labels), ``parents``
        (``region`` and ``density``), ``definition``, ``parameters``
        (``n_postcodes``, ``rho``, ``size_tilt`` and the 20 ``quotas``),
        ``coupling`` (the sixth coupling: parent ``density``, its indicator
        and ghost streams and the definition of the ghost) and ``stream``.
        Coordinates are not in it: `postcode_table` rebuilds them.

    Examples
    --------
    >>> from insbench.geography import postcode_dag_entry
    >>> entry = postcode_dag_entry(2000)
    >>> entry["parents"], entry["parameters"]["quotas"][:2], len(entry["categories"])
    (['region', 'density'], [425, 244], 2000)
    """
    geo = geometry(n_postcodes)
    return {
        "dtype": "categorical",
        "categories": list(geo.labels),
        "parents": ["region", "density"],
        "definition": (
            "U* = rho Z + sqrt(1 - rho^2) eps compared with the region's thresholds "
            "t_{r,j} = Phi^-1(S_j / S_{m-1}); Z the latent normal of density"
        ),
        "parameters": {
            "n_postcodes": geo.n_postcodes,
            "rho": COPULA_CORRELATION,
            "size_tilt": SIZE_TILT,
            "quotas": list(geo.quotas),
        },
        "coupling": {
            "parent": "density",
            "indicator_stream": COUPLING_STREAM,
            "ghost_stream": GHOST_STREAM,
            "ghost": "Z' ~ N(0, 1), the latent density position of an independent policy",
        },
        "stream": POSTCODE_STREAM,
    }


# --- sampler -------------------------------------------------------------------------


def _check_inputs(region: ArrayLike, latent: ArrayLike) -> tuple[IntArray, FloatArray]:
    codes = np.asarray(region)
    if codes.ndim != 1 or (codes.size and codes.dtype.kind not in "iu"):
        raise ValueError("region must be a one-dimensional array of integer region codes")
    codes = codes.astype(np.int64)
    if codes.size and (int(np.min(codes)) < 0 or int(np.max(codes)) >= len(REGIONS)):
        raise ValueError(f"region codes must lie in [0, {len(REGIONS) - 1}]")
    normal = np.asarray(latent, dtype=np.float64)
    if normal.shape != codes.shape:
        raise ValueError(
            f"latent must have one value per policy: shape {normal.shape} against "
            f"{codes.shape} region codes"
        )
    if not np.isfinite(normal).all():
        raise ValueError("latent must be finite")
    return codes, normal


def _copula_position(stream: StreamFactory, latent: FloatArray, d: float) -> FloatArray:
    r"""Return :math:`U^* = \rho_c Z^\text{used} + \sqrt{1 - \rho_c^2}\, \varepsilon` per policy.

    Steps 1 to 3 of `sample_postcodes`; `latent` and `d` are validated.
    """
    n = latent.size
    noise = _draw(stream(POSTCODE_STREAM).standard_normal(n), n, POSTCODE_STREAM)
    if d == 1.0:
        used = latent
    else:
        ghost = _draw(stream(GHOST_STREAM).standard_normal(n), n, GHOST_STREAM)
        if d == 0.0:
            used = ghost
        else:
            coupled = _draw(stream(COUPLING_STREAM).random(n), n, COUPLING_STREAM) < d
            used = np.where(coupled, latent, ghost)
    # IEEE basic operations only, so U* is the same on every platform.
    return np.asarray(COPULA_CORRELATION * used + _COPULA_RESIDUAL * noise, dtype=np.float64)


def sample_postcodes(
    stream: StreamFactory,
    region: ArrayLike,
    latent: ArrayLike,
    n_postcodes: int,
    *,
    dependence_strength: float,
) -> IntArray:
    r"""Draw the postcode of every policy with the copula of spec §12.5.

    With the policy's actual region :math:`r(i)` and the latent normal
    :math:`Z_i` of its density draw:

    1. :math:`\varepsilon_i \sim N(0, 1)`, one vectorised
       ``standard_normal`` draw from the stream ``postcode``;
    2. :math:`Z^\text{used}_i = Z_i` if the policy is coupled, otherwise the
       ghost :math:`Z'_i`;
    3. :math:`U^*_i = \rho_c Z^\text{used}_i + \sqrt{1 - \rho_c^2}\,
       \varepsilon_i`, :math:`\rho_c` = `COPULA_CORRELATION`;
    4. :math:`j^*_i = \#\{j : t_{r(i), j} \le U^*_i\}` (one ``searchsorted``
       per region), and the postcode is the one of urban rank :math:`k =
       n_{r(i)} - j^*_i` in region :math:`r(i)`.

    The sixth coupling (postcode to density position, D-055): policy
    :math:`i` is coupled iff :math:`u_i < d`, :math:`u_i \sim U[0, 1)` from
    the stream ``couple_postcode``, drawn for every policy iff :math:`0 < d <
    1`; the ghost :math:`Z'_i \sim N(0, 1)`, the density position of an
    independent policy, comes from the stream ``ghost_density``, drawn for
    every policy iff :math:`d < 1`. At :math:`d = 1` neither stream is used;
    at :math:`d = 0` every policy uses its ghost.

    Properties: :math:`Z^\text{used} \sim N(0, 1)` independently of the
    region, so :math:`\Pr(\text{postcode} \mid r) = \pi_{r,j}` exactly at
    every :math:`d`; within a region :math:`\operatorname{corr}(Z, U^*) = d
    \rho_c`; the postcode always lies in the policy's actual region; and
    policy :math:`i`'s postcode depends only on its own draws, so the output
    is prefix-stable.

    Parameters
    ----------
    stream : callable
        Maps ``"postcode"``, ``"couple_postcode"`` and ``"ghost_density"`` to
        generators, as `insbench.portfolio.StreamFactory` (the portfolio
        passes the sample streams ``features/<name>``). Each generator is
        used for one draw of length ``n``, and only when it is needed.
    region : array-like
        int64 codes of the policies' actual regions (0 for R01 to 19 for
        R20), shape ``(n,)``.
    latent : array-like
        The standard normal :math:`Z` of each policy's density draw
        (``log D = m_r + 1.1 Z``, before the clip), shape ``(n,)``: the
        latent position, not the observed density.
    n_postcodes : int
        Number of postcodes, 200 to 5000.
    dependence_strength : float
        The knob :math:`d` in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        int64 postcode codes (positions in `Geometry.labels`), shape ``(n,)``;
        `postcode_categorical` turns them into the column.

    Raises
    ------
    TypeError
        If `n_postcodes` or `dependence_strength` is not a number.
    ValueError
        If an argument is out of range, `region` and `latent` differ in shape,
        or `latent` is not finite.

    See Also
    --------
    draw_postcodes : The portfolio's draw from the sample streams.
    reference_postcodes : The reference sample's draw from the world streams.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.geography import geometry, sample_postcodes
    >>> from insbench.rng import sample_stream
    >>> region = np.array([0, 0, 19, 5])
    >>> latent = np.array([-2.0, 2.0, 0.0, 0.5])
    >>> codes = sample_postcodes(
    ...     lambda name: sample_stream(0, "features", name), region, latent, 2000,
    ...     dependence_strength=1.0,
    ... )
    >>> bool((geometry(2000).region[codes] == region).all())  # nested in the region
    True
    """
    geo = geometry(n_postcodes)
    d = _check_dependence(dependence_strength)
    codes, normal = _check_inputs(region, latent)
    n = codes.size

    position = _copula_position(stream, normal, d)
    out = np.empty(n, dtype=np.int64)
    for r in range(len(REGIONS)):  # a loop over regions, not over policies
        members = np.flatnonzero(codes == r)
        if members.size:
            urban = np.searchsorted(geo.thresholds[r], position[members], side="right")
            out[members] = geo.offsets[r + 1] - 1 - urban  # the rank n_r - j* within r
    return out


def draw_postcodes(
    seed: int,
    region: ArrayLike,
    latent: ArrayLike,
    n_postcodes: int,
    *,
    dependence_strength: float,
) -> IntArray:
    """Draw the postcodes of a portfolio from the sample streams ``features/...``.

    `sample_postcodes` with the streams ``features/postcode``,
    ``features/couple_postcode`` and ``features/ghost_density`` fed by
    `seed`.

    Parameters
    ----------
    seed : int
        Sample seed, in ``[0, 2**128)``.
    region, latent, n_postcodes, dependence_strength
        As for `sample_postcodes`.

    Returns
    -------
    numpy.ndarray
        int64 postcode codes, one per policy.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.geography import draw_postcodes
    >>> codes = draw_postcodes(0, np.zeros(3, dtype=np.int64), np.zeros(3), 200,
    ...                        dependence_strength=0.5)
    >>> codes.shape, bool((codes < 43).all())  # R01 holds the first 43 labels at n = 200
    ((3,), True)
    """
    return sample_postcodes(
        lambda name: sample_stream(seed, "features", name),
        region,
        latent,
        n_postcodes,
        dependence_strength=dependence_strength,
    )


def reference_postcodes(
    dgp_seed: int, region: ArrayLike, latent: ArrayLike, n_postcodes: int
) -> IntArray:
    """Draw the postcodes of the reference sample from the world stream ``ref/postcode``.

    `sample_postcodes` at ``dependence_strength = 1`` with the stream
    ``ref/postcode`` fed by `dgp_seed` (spec §12.3): the reference sample
    uses its own region and density draws and never a coupling or ghost
    stream.

    Parameters
    ----------
    dgp_seed : int
        World seed, in ``[0, 2**128)``.
    region, latent, n_postcodes
        As for `sample_postcodes`, for the reference policies.

    Returns
    -------
    numpy.ndarray
        int64 postcode codes, one per reference policy.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.geography import reference_postcodes
    >>> a = reference_postcodes(7, np.array([3, 3]), np.array([0.1, -0.1]), 200)
    >>> b = reference_postcodes(7, np.array([3, 3]), np.array([0.1, -0.1]), 200)
    >>> bool((a == b).all())
    True
    """
    return sample_postcodes(
        lambda name: world_stream(dgp_seed, "ref", name),
        region,
        latent,
        n_postcodes,
        dependence_strength=1.0,
    )
