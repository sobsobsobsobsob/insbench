"""The high-cardinality columns in the Poisson regressions (spec §12.10; D-089, D-099).

``vehicle_model`` and ``postcode`` (`insbench.portfolio.HIGH_CARDINALITY_FEATURES`,
the "hc" columns) have hundreds or thousands of levels, each nested in a
parent of the v0.2 design: a vehicle model in its brand, a postcode in its
region. This module holds what the regressions that read them share:

* the validation of the columns (`learn_columns` at fit,
  `HighCardinalityColumn.codes` at predict): a pandas ``Categorical`` whose
  categories are exactly, in order, the labels of
  `insbench.portfolio.vehicle_model_catalogue` or of
  `insbench.geography.postcode_table` for ``n`` = the number of categories
  (``TypeError`` for another dtype, ``ValueError`` for another list; a
  missing value raises unless the caller accepts it, as the flat
  regressions and ``PoissonGLMM`` do, spec §13.9);
* the parent of every level (`HighCardinalityColumn.parents`), taken from
  those tables and never from the labels' text;
* the reference level of every parent (`parent_references`, D-099) and the
  one-hot block of the flat regressions (`flat_block`);
* the flat design and fit of `PoissonGLM` and `PoissonGAM` (`FlatDesign`,
  `fit_flat_poisson`): their v0.2 design followed by one unpenalised one-hot
  block per hc column, fitted by the sparse engine
  (`insbench.baselines._sparse`). A missing level (rule 3 of spec §13.9)
  takes its parent's effect: its row of the block is zero, as at the
  parent's reference level, and the references are chosen on the training
  rows with an observed level.

``PoissonGLMM`` builds its random-effect blocks on the same validation and
codes; a missing level gets no random effect there (``b = 0``, its parent's
fixed effect, `insbench.baselines.glmm`). `GammaGLM` and the LightGBM models
do not use this module: the gamma GLM ignores the hc columns, and LightGBM
takes them as integer codes (`insbench.baselines.lgbm`).
"""

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from insbench.baselines._base import FloatArray
from insbench.baselines._defects import fsum_by_level
from insbench.baselines._regression import Design, RegressionFit
from insbench.baselines._sparse import OneHotBlock, design_columns, fit_sparse_poisson
from insbench.geography import MAX_POSTCODES, MIN_POSTCODES, postcode_table
from insbench.portfolio import (
    CATEGORIES,
    HIGH_CARDINALITY_FEATURES,
    VEHICLE_MODEL_RANGE,
    vehicle_model_catalogue,
)

IntArray = npt.NDArray[np.int64]

PARENTS: Final[Mapping[str, str]] = MappingProxyType(
    {"vehicle_model": "vehicle_brand", "postcode": "region"}
)
"""The parent feature of each hc column: the v0.2 categorical its levels are nested in."""

SOURCES: Final[Mapping[str, str]] = MappingProxyType(
    {"vehicle_model": "vehicle_model_catalogue", "postcode": "postcode_table"}
)
"""The function whose labels are the category list of each hc column, for messages."""

_SIZES: Final[Mapping[str, tuple[int, int]]] = MappingProxyType(
    {"vehicle_model": VEHICLE_MODEL_RANGE, "postcode": (MIN_POSTCODES, MAX_POSTCODES)}
)


# --- the columns -----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class HighCardinalityColumn:
    """An hc column of a given size: its labels and the parent of every level.

    Build one with `high_cardinality_column` (cached per name and size) or,
    from the training features, with `learn_columns`. Its arrays are
    read-only.

    Attributes
    ----------
    name : str
        ``"vehicle_model"`` or ``"postcode"``.
    labels : tuple of str
        The category list: ``vehicle_model_catalogue(n).labels`` or the
        ``postcode`` labels of ``postcode_table(n)``, in that order. Code
        ``j`` is level ``labels[j]``.
    parents : numpy.ndarray
        int64, shape ``(n,)``: the parent of every level as a code of
        ``CATEGORIES[parent]``, the brand of a model
        (`insbench.portfolio.VehicleModelCatalogue.brand_codes`) or the region
        of a postcode (the ``region`` column of ``postcode_table(n)``).

    Examples
    --------
    >>> from insbench.baselines._highcard import high_cardinality_column
    >>> column = high_cardinality_column("vehicle_model", 24)
    >>> column.parent, column.n_levels, column.n_parents
    ('vehicle_brand', 24, 12)
    >>> column.labels[2], column.parents[:4]
    ('B02-001', array([0, 0, 1, 1]))
    """

    name: str
    labels: tuple[str, ...]
    parents: IntArray

    @property
    def parent(self) -> str:
        """The parent feature: ``"vehicle_brand"`` or ``"region"``."""
        return PARENTS[self.name]

    @property
    def n_levels(self) -> int:
        """Number of levels (categories)."""
        return len(self.labels)

    @property
    def n_parents(self) -> int:
        """Number of levels of the parent feature: 12 brands or 20 regions."""
        return len(CATEGORIES[self.parent])

    def codes(self, X: pd.DataFrame, model: str, *, missing: bool = False) -> IntArray:  # noqa: N803
        """Return the code of every policy's level, checking the column of `X`.

        At fit the column was checked against the tables by `learn_columns`;
        at predict it must have exactly the categories it had at fit.

        Parameters
        ----------
        X : pandas.DataFrame
            Features with the column `name`.
        model : str
            Name of the model, for messages.
        missing : bool, default False
            Whether a missing value is accepted, with the code -1 (the flat
            regressions and ``PoissonGLMM``, rule 3 of spec §13.9). The
            categories are checked either way. Keyword only.

        Returns
        -------
        numpy.ndarray
            int64 codes from 0 to ``n_levels - 1``, the positions in `labels`,
            whatever code dtype pandas chose; -1 for a missing value when
            `missing` is true.

        Raises
        ------
        TypeError
            If the column is not a pandas ``Categorical``.
        ValueError
            If `X` lacks the column or has it twice, if its categories are not
            exactly `labels` (the message names both numbers of categories),
            or if a value is missing and `missing` is false.

        Examples
        --------
        >>> import pandas as pd
        >>> from insbench.baselines._highcard import high_cardinality_column
        >>> column = high_cardinality_column("vehicle_model", 24)
        >>> X = pd.DataFrame(
        ...     {"vehicle_model": pd.Categorical(["B01-002", "B12-001"], categories=column.labels)}
        ... )
        >>> column.codes(X, "PoissonGLM")
        array([ 1, 22])
        >>> X.loc[0, "vehicle_model"] = None
        >>> column.codes(X, "PoissonGLM", missing=True)
        array([-1, 22])
        >>> X["vehicle_model"] = X["vehicle_model"].cat.remove_categories(["B12-002"])
        >>> column.codes(X, "PoissonGLM")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        ValueError: PoissonGLM was fitted with 24 categories of 'vehicle_model', but X has 23: ...
        """
        series = _column(X, self.name, model)
        categories = tuple(_categorical_dtype(series, self.name, model).categories)
        if categories != self.labels:
            other = " other ones" if len(categories) == self.n_levels else ""
            raise ValueError(
                f"{model} was fitted with {self.n_levels:,} categories of {self.name!r}, but X "
                f"has {len(categories):,}{other}: the column must have exactly the categories "
                "seen at fit, in the same order"
            )
        codes = np.asarray(series.array.codes, dtype=np.int64)
        absent = codes < 0
        if not missing and absent.any():
            raise ValueError(
                f"column {self.name!r} of X has {int(np.count_nonzero(absent)):,} missing "
                f"values (first at row {int(np.argmax(absent))}); {model} needs a level for "
                "every policy"
            )
        return codes


@functools.lru_cache(maxsize=32)
def _build_column(name: str, n_levels: int) -> HighCardinalityColumn:
    if name == "vehicle_model":
        catalogue = vehicle_model_catalogue(n_levels)
        labels, parents = catalogue.labels, np.array(catalogue.brand_codes, dtype=np.int64)
    else:
        table = postcode_table(n_levels)
        labels = tuple(str(label) for label in table["postcode"].cat.categories)
        if tuple(table["region"].cat.categories) != CATEGORIES["region"]:  # pragma: no cover
            raise AssertionError("postcode_table has other regions than the portfolio")
        parents = np.asarray(table["region"].cat.codes, dtype=np.int64)
    parents.setflags(write=False)
    return HighCardinalityColumn(name=name, labels=labels, parents=parents)


def high_cardinality_column(name: str, n_levels: int) -> HighCardinalityColumn:
    """Return the hc column `name` with `n_levels` levels (cached).

    Parameters
    ----------
    name : str
        ``"vehicle_model"`` or ``"postcode"``.
    n_levels : int
        Number of levels: 24 to 2000 vehicle models, or 200 to 5000
        postcodes.

    Returns
    -------
    HighCardinalityColumn
        The same object for the same arguments (an LRU cache of 32 entries).

    Raises
    ------
    TypeError
        If `n_levels` is not an integer.
    ValueError
        If `name` is not an hc column or `n_levels` is outside its range.

    Examples
    --------
    >>> from insbench.baselines._highcard import high_cardinality_column
    >>> column = high_cardinality_column("postcode", 250)
    >>> column.labels[0], column.labels[-1], int(column.parents[0]), int(column.parents[-1])
    ('P00001', 'P00250', 0, 19)
    """
    if name not in HIGH_CARDINALITY_FEATURES:
        raise ValueError(
            f"{name!r} is not a high-cardinality column; expected one of "
            f"{', '.join(HIGH_CARDINALITY_FEATURES)}"
        )
    if isinstance(n_levels, bool | np.bool_) or not isinstance(n_levels, int | np.integer):
        raise TypeError(f"n_levels must be an int, got {type(n_levels).__name__}")
    low, high = _SIZES[name]
    if not low <= int(n_levels) <= high:
        raise ValueError(f"a {name!r} column has {low} to {high} levels, got {n_levels}")
    return _build_column(name, int(n_levels))


def present_columns(X: pd.DataFrame) -> tuple[str, ...]:  # noqa: N803
    """Return the hc columns that `X` has, in the order of the design (``vehicle_model`` first).

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.baselines._highcard import present_columns
    >>> present_columns(pd.DataFrame(columns=["postcode", "aux_01", "vehicle_model"]))
    ('vehicle_model', 'postcode')
    >>> present_columns(pd.DataFrame(columns=["driver_age"]))
    ()
    """
    return tuple(name for name in HIGH_CARDINALITY_FEATURES if name in X.columns)


def _column(X: pd.DataFrame, name: str, model: str) -> Any:  # noqa: N803
    """Return the column `name` of `X` as a Series, or raise if it is absent or repeated."""
    if name not in X.columns:
        raise ValueError(
            f"X lacks the columns [{name!r}] that {model} uses; "
            "predict needs the same feature columns as fit"
        )
    series = X[name]
    if isinstance(series, pd.DataFrame):
        raise ValueError(f"X must have exactly one column named {name!r}")
    return series


def _categorical_dtype(series: Any, name: str, model: str) -> Any:
    dtype = series.dtype
    if not isinstance(dtype, pd.CategoricalDtype):
        raise TypeError(
            f"{model} needs the column {name!r} of X as a pandas Categorical whose categories "
            f"are the labels of {SOURCES[name]}(n), got dtype {dtype}"
        )
    return dtype


def learn_columns(X: pd.DataFrame, model: str) -> tuple[HighCardinalityColumn, ...]:  # noqa: N803
    """Return the hc columns of the training features, checked against their tables.

    A column named ``vehicle_model`` or ``postcode``, when present, must be a
    pandas ``Categorical`` (ordered or not) whose categories are exactly, in
    order, the labels of ``vehicle_model_catalogue(n)`` or of
    ``postcode_table(n)``, with ``n`` the number of its categories (spec
    §12.10). Task data always qualify. Missing values are handled later, by
    `HighCardinalityColumn.codes`.

    Parameters
    ----------
    X : pandas.DataFrame
        The training features.
    model : str
        Name of the model, for messages.

    Returns
    -------
    tuple of HighCardinalityColumn
        One per hc column of `X`, ``vehicle_model`` first; empty without hc
        columns.

    Raises
    ------
    TypeError
        If an hc column is not a pandas ``Categorical``.
    ValueError
        If `X` has an hc column twice, or its categories are not the labels
        of the table of their number.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.baselines._highcard import learn_columns
    >>> from insbench.geography import postcode_table
    >>> X = pd.DataFrame({"postcode": postcode_table(200)["postcode"].iloc[[5, 7]]})
    >>> [(column.name, column.n_levels) for column in learn_columns(X, "PoissonGLM")]
    [('postcode', 200)]
    >>> X["postcode"] = X["postcode"].astype(str)
    >>> learn_columns(X, "PoissonGLM")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    TypeError: PoissonGLM needs the column 'postcode' of X as a pandas Categorical ...
    """
    columns = []
    for name in present_columns(X):  # a loop over at most two columns
        dtype = _categorical_dtype(_column(X, name, model), name, model)
        categories = tuple(dtype.categories)
        n = len(categories)
        low, high = _SIZES[name]
        source = SOURCES[name]
        if not low <= n <= high:
            raise ValueError(
                f"{model} needs the categories of the column {name!r} of X to be the labels of "
                f"{source}(n), for n from {low} to {high}, but the column has {n:,} categories"
            )
        column = high_cardinality_column(name, n)
        if categories != column.labels:
            first = next(
                index
                for index, (got, want) in enumerate(zip(categories, column.labels, strict=True))
                if got != want
            )
            raise ValueError(
                f"{model} needs the categories of the column {name!r} of X to be exactly, in "
                f"order, the {n:,} labels of {source}({n}); category {first} is "
                f"{categories[first]!r}, expected {column.labels[first]!r}"
            )
        columns.append(column)
    return tuple(columns)


# --- the reference of every parent (D-099) ----------------------------------------------


def level_exposure(codes: npt.ArrayLike, exposure: npt.ArrayLike, n_levels: int) -> FloatArray:
    """Return the training exposure of every level, each an exactly rounded sum.

    The exposure of a level is ``math.fsum`` of its policies' exposures, so it
    does not depend on the order of the rows (spec §12.10); it is
    `insbench.baselines._defects.fsum_by_level`.

    Parameters
    ----------
    codes : array_like
        Integer level of every policy, from 0 to ``n_levels - 1``.
    exposure : array_like
        Exposure of every policy, the same shape as `codes`.
    n_levels : int
        Number of levels.

    Returns
    -------
    numpy.ndarray
        float64 of shape ``(n_levels,)``; 0 for a level without policies.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.baselines._highcard import level_exposure
    >>> level_exposure(np.array([2, 0, 2]), np.array([0.1, 0.5, 0.2]), 4)
    array([0.5, 0. , 0.3, 0. ])
    """
    return fsum_by_level(codes, exposure, n_levels)


def parent_references(
    codes: npt.ArrayLike,
    parents: npt.ArrayLike,
    counts: npt.ArrayLike,
    exposure: npt.ArrayLike,
) -> IntArray:
    """Return the reference level of every parent: the flat regressions' rule (D-099).

    The reference of a parent is, among its levels with at least one training
    claim, the one with the most training exposure (`level_exposure`), the
    smallest code on a tie. A parent without training claims takes, among all
    its levels, the one with the most training exposure, the smallest code
    on a tie (hence its smallest code when it has no training policy). A
    reference without claims would leave the parent's effect without a
    finite estimate: its rate would go to 0 while the other levels have
    claims (spec §12.10).

    Parameters
    ----------
    codes : array_like
        Integer level of every training policy, from 0 to ``L - 1``.
    parents : array_like
        Integer parent of every level, shape ``(L,)``, from 0 to ``P - 1``
        with ``P = max(parents) + 1``.
    counts : array_like
        Claim counts of the training policies.
    exposure : array_like
        Exposures of the training policies.

    Returns
    -------
    numpy.ndarray
        int64 of shape ``(P,)``: the reference level of every parent, -1 for
        a parent code that no level has.

    Examples
    --------
    Levels 0-2 belong to parent 0 and levels 3-4 to parent 1. Level 1 has the
    most exposure but no claim, so level 2 is the reference of parent 0;
    parent 1 has no claim at all, so its level with the most exposure is:

    >>> import numpy as np
    >>> from insbench.baselines._highcard import parent_references
    >>> codes = np.array([0, 1, 1, 2, 4, 3, 4])
    >>> counts = np.array([1, 0, 0, 2, 0, 0, 0])
    >>> exposure = np.array([0.2, 1.0, 1.0, 0.5, 0.3, 0.5, 0.3])
    >>> parent_references(codes, [0, 0, 0, 1, 1], counts, exposure)
    array([2, 4])
    """
    level = np.asarray(codes, dtype=np.intp)
    parent = np.asarray(parents, dtype=np.int64)
    n_levels = parent.size
    claimed = np.bincount(level[np.asarray(counts) > 0], minlength=n_levels) > 0
    exposed = level_exposure(level, exposure, n_levels)
    n_parents = int(np.max(parent)) + 1 if n_levels else 0
    references = np.full(n_parents, -1, dtype=np.int64)
    for code in range(n_parents):  # a loop over parents
        members = np.flatnonzero(parent == code)
        if members.size == 0:
            continue
        candidates = members[claimed[members]] if claimed[members].any() else members
        # argmax returns the first maximum: the smallest code on a tie.
        references[code] = candidates[int(np.argmax(exposed[candidates]))]
    return references


def flat_block(
    column: HighCardinalityColumn,
    codes: npt.ArrayLike,
    counts: npt.ArrayLike,
    exposure: npt.ArrayLike,
) -> OneHotBlock:
    """Return the one-hot block of an hc column in the flat regressions.

    One indicator per level except the reference of each parent
    (`parent_references`), in code order, named ``"<column>[<label>]"`` and
    unpenalised. With the one-hot columns of the parent in the v0.2 design
    and the intercept, the block spans the full one-hot of the column.

    Parameters
    ----------
    column : HighCardinalityColumn
        The column.
    codes : array_like
        Its training codes (`HighCardinalityColumn.codes`).
    counts : array_like
        Claim counts of the training policies.
    exposure : array_like
        Exposures of the training policies.

    Returns
    -------
    OneHotBlock
        ``column.n_levels - column.n_parents`` columns.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.baselines._highcard import flat_block, high_cardinality_column
    >>> column = high_cardinality_column("vehicle_model", 24)  # two models per brand
    >>> codes = np.arange(24)
    >>> counts = np.tile([0, 1], 12)  # the second model of every brand has the claim
    >>> block = flat_block(column, codes, counts, np.ones(24))
    >>> block.width, block.columns[:2]
    (12, ('vehicle_model[B01-001]', 'vehicle_model[B02-001]'))
    """
    references = parent_references(codes, column.parents, counts, exposure)
    return OneHotBlock(
        column.name,
        column.labels,
        references=tuple(sorted(int(code) for code in references if code >= 0)),
    )


# --- the flat design and its fit -------------------------------------------------------


class FlatDesign(Design):
    """The v0.2 design of a Poisson regression, then one one-hot block per hc column.

    The design of the flat `PoissonGLM` and `PoissonGAM` (spec §12.10): the
    columns of `base`, then the columns of each block (`flat_block`),
    ``vehicle_model`` first. The references of the blocks were chosen on the
    training data and are fixed with the design. A policy whose hc value is
    missing has a zero row in that block, which is the prediction at its
    parent's reference level (rule 3 of spec §13.9), as for a level without
    a column.

    Parameters
    ----------
    base : Design
        The v0.2 design, learned from the training features; its first column
        is the intercept.
    columns : sequence of HighCardinalityColumn
        The hc columns, in design order.
    blocks : sequence of OneHotBlock
        Their blocks, one per column, in the same order.
    model : str
        Name of the model, for messages.

    Raises
    ------
    ValueError
        If a column name of a block is also a column of `base` (an extra
        numeric column of ``X`` named like an indicator).
    """

    def __init__(
        self,
        base: Design,
        columns: Sequence[HighCardinalityColumn],
        blocks: Sequence[OneHotBlock],
        model: str,
    ) -> None:
        self.base = base
        self.high_cardinality = tuple(columns)
        self.blocks = tuple(blocks)
        if [column.name for column in self.high_cardinality] != [b.name for b in self.blocks]:
            raise ValueError("FlatDesign needs one block per hc column, in the same order")
        self.model = model
        taken = set(base.columns)
        clash = [name for block in self.blocks for name in block.columns if name in taken]
        if clash:
            raise ValueError(f"X has the columns {clash[:10]}, whose names are taken by the design")
        self.columns = design_columns(base.columns, self.blocks)

    def codes(self, X: pd.DataFrame) -> list[IntArray]:  # noqa: N803
        """Return the codes of every hc column of `X`, checked against the fit; -1 if missing."""
        return [column.codes(X, self.model, missing=True) for column in self.high_cardinality]

    def matrix(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        """Return the dense design matrix, shape ``(len(X), len(columns))``.

        The fit never forms it (it would take gigabytes at the level-3
        preset); it is for checks on small data.
        """
        base = self.base.matrix(X)
        matrix = np.zeros((len(X), len(self.columns)), dtype=np.float64)
        matrix[:, : base.shape[1]] = base
        start = base.shape[1]
        rows = np.arange(len(X))
        for block, codes in zip(self.blocks, self.codes(X), strict=True):
            # One more entry, -1, for the code -1 of a missing value: no column.
            position = np.full(block.n_levels + 1, -1, dtype=np.intp)
            position[block.levels] = np.arange(start, start + block.width)
            present = position[codes] >= 0
            matrix[rows[present], position[codes][present]] = 1.0
            start += block.width
        return matrix

    def linear_predictor(self, X: pd.DataFrame, params: FloatArray) -> FloatArray:  # noqa: N803
        """Return the log rate: the base design's, plus the effect of each policy's levels."""
        codes = self.codes(X)
        start = len(self.base.columns)
        out = self.base.linear_predictor(X, params[:start])
        for block, level in zip(self.blocks, codes, strict=True):
            # One more effect, 0, for the code -1 of a missing value (rule 3 of spec §13.9).
            effects = np.append(block.effects(params[start : start + block.width]), 0.0)
            out += effects[level]
            start += block.width
        return out


def fit_flat_poisson(
    base: Design,
    X: pd.DataFrame,  # noqa: N803
    counts: FloatArray,
    exposure: FloatArray,
    *,
    model: str,
    stacklevel: int = 3,
) -> tuple[FlatDesign, RegressionFit]:
    """Fit the flat Poisson regression: `base` plus the hc blocks, by the sparse engine.

    The design is `FlatDesign`; the fit is `insbench.baselines._sparse.fit_sparse_poisson`
    without penalty (spec §12.10): levels without training claims are dropped
    with one ``RuntimeWarning`` and their policies left out (D-045), so they
    are predicted at their parent's reference rate; levels without training
    policies are dropped silently; dependent columns get coefficient 0 and a
    NaN covariance in their own rows and columns only. The covariance is
    HC0.

    A missing hc value (rule 3 of spec §13.9) takes its parent's effect: the
    references of the block are chosen on the training policies with an
    observed level, and a policy with a missing level has a zero row in the
    block (it enters the engine with the code of a reference level, which
    has no column). Without missing values the fit is that of v0.3.

    Parameters
    ----------
    base : Design
        The v0.2 design learned from `X` (``PoissonGLM``: the linear design
        and the extra numeric columns; ``PoissonGAM``: its splines and one-hot
        columns), possibly with the missing indicators of spec §13.9
        (`insbench.baselines._regression.DefectDesign`); its first column is
        the intercept.
    X : pandas.DataFrame
        The training features, with at least one hc column.
    counts : numpy.ndarray
        Claim counts as float64.
    exposure : numpy.ndarray
        Exposures, strictly positive; the baselines pass the capped exposure
        ``min(e, 1)`` (rule 5 of spec §13.9), which the references use too.
    model : str
        Name of the model, for messages.
    stacklevel : int, default 3
        As for `warnings.warn`, counted from this function: 3 attributes the
        warnings to the caller of the model's ``fit``.

    Returns
    -------
    design : FlatDesign
        The design, with the references chosen on the training data.
    fit : RegressionFit
        Coefficients in the order of ``design.columns``, the HC0 covariance,
        whether Newton's method converged and its number of iterations.

    Raises
    ------
    TypeError, ValueError
        If an hc column is invalid (`learn_columns`,
        `HighCardinalityColumn.codes`), or as the engine raises: no claims,
        or no more kept policies than remaining unpenalised columns.
    RuntimeError
        If the coefficients are not finite.

    Warns
    -----
    RuntimeWarning
        As the engine warns: columns without training claims, fitted rates
        below ``MIN_RATE_RATIO`` times the overall rate, no convergence.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench.baselines._highcard import fit_flat_poisson, high_cardinality_column
    >>> from insbench.baselines.glm import _LinearDesign
    >>> from insbench.portfolio import sample_features
    >>> from insbench.rng import sample_stream
    >>> n = 4000
    >>> X = sample_features(
    ...     lambda name: sample_stream(0, "features", name), n, dependence_strength=1.0
    ... )
    >>> labels = high_cardinality_column("vehicle_model", 24).labels
    >>> brand = X["vehicle_brand"].cat.codes.to_numpy()
    >>> X["vehicle_model"] = pd.Categorical.from_codes(2 * brand + np.arange(n) % 2, labels)
    >>> exposure = np.ones(n)
    >>> counts = sample_stream(0, "claims").poisson(0.5, n).astype(np.float64)
    >>> design, fit = fit_flat_poisson(_LinearDesign(()), X, counts, exposure, model="M")
    >>> len(design.columns), design.columns[39], fit.converged
    (51, 'vehicle_model[B01-001]', True)
    """
    stacklevel = int(stacklevel)
    columns = learn_columns(X, model)
    codes = [column.codes(X, model, missing=True) for column in columns]
    blocks = []
    fit_codes = []
    for column, level in zip(columns, codes, strict=True):  # a loop over at most two columns
        observed = level >= 0
        if bool(observed.all()):
            block = flat_block(column, level, counts, exposure)
            fit_codes.append(level)
        else:
            block = flat_block(column, level[observed], counts[observed], exposure[observed])
            if not block.references:  # pragma: no cover - every parent has a level
                raise AssertionError(f"the block of {column.name!r} has no reference level")
            # Any reference level has no column, so its code gives the zero row of rule 3.
            fit_codes.append(np.where(observed, level, block.references[0]))
        blocks.append(block)
    design = FlatDesign(base, columns, blocks, model)
    fit = fit_sparse_poisson(
        base.matrix(X),
        fit_codes,
        counts,
        exposure,
        dense_names=base.columns,
        blocks=blocks,
        model=model,
        stacklevel=stacklevel + 1,
    )
    if fit.covariance is None:  # pragma: no cover - a fit without penalty has one
        raise AssertionError("the sparse engine returned no covariance for a fit without penalty")
    result = RegressionFit(
        params=fit.params, covariance=fit.covariance, converged=fit.converged, n_iter=fit.n_iter
    )
    return design, result
