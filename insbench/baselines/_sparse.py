"""The sparse penalised Poisson engine of the regressions with high-cardinality columns.

Spec §12.10 (D-099). The engine fits

``N_i ~ Poisson(e_i exp(eta_i))``,  ``eta_i = f_i' beta + sum_k b_{k, c_k(i)}``

by maximising the penalised log-likelihood

``L(theta) = sum_i [N_i eta_i - e_i exp(eta_i)] - 1/2 sum_k b_k' P_k b_k``

with a dense block ``F`` (rows ``f_i``, first column the intercept), one-hot
blocks ``k`` given by integer codes ``c_k(i)`` (`OneHotBlock`: a level
without a column, a reference, has ``b = 0``) and an optional penalty ``P_k``
per block (symmetric, positive definite on the block), ``theta = (beta, b_1,
...)``. Columns of ``F`` and of blocks without a penalty are *unpenalised*.
The design ``X = [F | Z_1 | ...]`` is held as a CSR matrix and never as a
dense ``n x p`` array. The Gram matrix of step 5 is assembled like those of
the class ceilings (`insbench.ceilings`, spec §8.7): scipy's single-threaded
sparse product, exactly symmetrised, so the rank decisions do not depend on
BLAS. The weighted Gram matrices ``X' diag(w) X`` of steps 7 and 9 and of
`hessian_inverse`, up to about 100 per ``PoissonGLMM`` fit, are assembled
block by block (`_weighted_gram`): ``F' W F`` by BLAS, exactly
symmetrised; ``Z_k' W F`` by a sparse-dense product; ``Z_k' W Z_k``, which
is diagonal, and ``Z_j' W Z_k`` by `numpy.bincount` over the columns and
the pairs of columns of the policies. They equal the sparse product to
rounding (entries within ``2 (n + 1) u sqrt(G_jj G_kk)``, ``u = 2**-53``),
and the penalties are added on the block diagonal. Only the dense ``p x p``
matrices go through LAPACK. Agreement to rounding does not carry over to
decisions taken at the edge of positive definiteness: on a near-singular
Hessian a rounding-level difference can decide the Cholesky test of
`hessian_inverse` either way (seen on a 300-policy level-3 portfolio, where
the sparse product gave the ``RuntimeError`` and this assembly a fit).

Steps
-----
`prepare_problem` runs steps 1-5 once; `fit_problem` runs steps 6-9 and can
be called again with other penalties (the inner fits of
``PoissonGLMM``); `fit_sparse_poisson` does both.

1. No claims: ``ValueError``.
2. D-045 in one pass, on the unpenalised columns: a column that is
   non-negative, non-zero on some training policy and zero on every policy
   with claims is dropped (coefficient 0, covariance NaN), and the policies
   where it is non-zero are left out of the fit. One ``RuntimeWarning``
   gives the number of such columns, the first 10 names in design order and
   the number of policies left out. Penalised columns are never dropped.
3. Unpenalised columns that are zero on every kept policy are dropped
   silently. One pass suffices, and the code asserts it: a left-out policy
   lies in the support of a dropped column, so it has no claim, and every
   kept column that had a claim keeps it.
4. With ``n_fit`` kept policies and ``k`` remaining unpenalised columns,
   ``n_fit <= k`` raises ``ValueError`` (the text of the statsmodels path).
   The refusal comes before the warning of step 2, as in the statsmodels
   path, so a refused fit raises without warning.
5. Rank: LAPACK ``dpstrf`` of the exposure-weighted Gram matrix of the
   remaining unpenalised columns on the kept policies, scaled to unit
   diagonal, stopped at `insbench.ceilings.RANK_TOLERANCE`. Columns outside
   the pivoted rank are dependent: coefficient 0, covariance NaN in their
   rows and columns only.
6. Start: the intercept at ``log(sum N / sum e)`` of the kept policies, every
   other coefficient 0, or a given start (a warm start).
7. Newton's method, at most `MAX_ITERATIONS` iterations: with ``mu_i = e_i
   exp(eta_i)``, ``g = X'(N - mu) - P theta`` and ``H = X' diag(mu) X + P``,
   solve ``H delta = g`` by Cholesky after unit-diagonal scaling (on the
   columns kept by ``dpstrf`` of the scaled ``H`` when that fails, step 0
   elsewhere). With ``d = X delta`` and the change of the objective for the
   step size ``a``, summed term by term,
   ``G(a) = sum_i [N_i a d_i - mu_i expm1(a d_i)] - a (P theta)'delta
   - a^2 delta'P delta / 2``:

   * ``max |d_i| < 1e-10`` (`STEP_TOLERANCE`): take the full step; converged;
   * else ``|G(1)| < 1e-12 (|L(theta)| + 1)`` (`GAIN_TOLERANCE`): take the
     full step if ``G(1) >= 0``; converged. This stops a fit whose estimate
     does not exist in some direction, where ``d`` stays of order 1 while
     the gain vanishes;
   * else take the largest ``a`` in ``1, 1/2, ..., 2**-59`` with
     ``G(a) >= 0``; if there is none, stop: not converged.

   A fit that stops without converging warns (``RuntimeWarning``), unless
   asked not to. Coefficients that are not finite raise ``RuntimeError``.
8. Separation check: a fitted training rate ``mu_i / e_i`` below
   ``MIN_RATE_RATIO`` times ``sum N / sum e`` of the kept policies gives the
   ``RuntimeWarning`` of the statsmodels path, with the same text.
9. Covariance, for fits without penalty: HC0, ``B M B`` with ``B = H^-1`` on
   the fitted columns and ``M = X' diag((N - mu)^2) X``, NaN in the rows and
   columns of the columns dropped by steps 2, 3 and 5.

The engine is deterministic: no random numbers, a fixed start, order and
tolerances. Results agree across platforms to rounding.
"""

import functools
import itertools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from scipy import linalg, sparse
from scipy.linalg import lapack

from insbench.baselines._base import FloatArray, quiet_matmul
from insbench.baselines._regression import MIN_RATE_RATIO
from insbench.ceilings import RANK_TOLERANCE, _gram, _independent

IntArray = npt.NDArray[np.intp]
BoolArray = npt.NDArray[np.bool_]

MAX_ITERATIONS: Final = 100
"""Newton iterations allowed before a fit stops without converging."""

STEP_TOLERANCE: Final = 1e-10
"""Newton's method converges when a step changes no linear predictor by this much or more."""

GAIN_TOLERANCE: Final = 1e-12
"""It also converges when the full step gains less than this times ``|L| + 1``."""

SYMMETRY_TOLERANCE: Final = 1e-12
"""A penalty may differ from its transpose by this much relative to its largest entry."""

MAX_NAMES: Final = 10
"""Number of column names that the warning of step 2 lists."""

_MAX_TRIALS: Final = 60  # step sizes 1, 1/2, ..., 2**-59: below any useful step


# --- the layout of the design ----------------------------------------------------------


@dataclass(frozen=True)
class OneHotBlock:
    """A block of indicator columns: one per level of a categorical, except its references.

    The column of a level is 1 for the policies of that level and 0
    elsewhere. A reference level has no column: its effect is 0, so its
    policies are predicted by the other blocks alone.

    Parameters
    ----------
    name : str
        Prefix of the column names: the column of a level is named
        ``"<name>[<label>]"``.
    labels : tuple of str
        Labels of the levels, in code order: code ``j`` is level ``labels[j]``.
    references : tuple of int, default ()
        Codes of the levels without a column, strictly increasing.
    penalised : bool, default False
        Whether the block carries a quadratic penalty. A penalised block is
        never dropped by the rules for unpenalised columns (steps 2, 3 and 5
        of the engine); its penalty is given to `fit_problem`.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If there are no levels, or a reference is not a code of a level.

    Examples
    --------
    >>> from insbench.baselines._sparse import OneHotBlock
    >>> block = OneHotBlock("colour", ("red", "green", "blue"), references=(0,))
    >>> block.columns
    ('colour[green]', 'colour[blue]')
    >>> block.levels
    array([1, 2])
    >>> block.effects(np.array([0.5, -0.25]))
    array([ 0.  ,  0.5 , -0.25])
    """

    name: str
    labels: tuple[str, ...]
    references: tuple[int, ...] = ()
    penalised: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be a str, got {type(self.name).__name__}")
        if not isinstance(self.labels, tuple) or not all(
            isinstance(label, str) for label in self.labels
        ):
            raise TypeError(f"labels of block {self.name!r} must be a tuple of str")
        if not self.labels:
            raise ValueError(f"block {self.name!r} needs at least one level")
        if not isinstance(self.references, tuple) or not all(
            isinstance(code, int | np.integer) and not isinstance(code, bool)
            for code in self.references
        ):
            raise TypeError(f"references of block {self.name!r} must be a tuple of int")
        codes = [int(code) for code in self.references]
        if any(b <= a for a, b in itertools.pairwise(codes)) or (
            codes and (codes[0] < 0 or codes[-1] >= len(self.labels))
        ):
            raise ValueError(
                f"references of block {self.name!r} must be strictly increasing codes from 0 "
                f"to {len(self.labels) - 1}, got {self.references}"
            )
        if not isinstance(self.penalised, bool):
            raise TypeError(f"penalised must be a bool, got {type(self.penalised).__name__}")

    @property
    def n_levels(self) -> int:
        """Number of levels, references included."""
        return len(self.labels)

    @property
    def width(self) -> int:
        """Number of columns: the levels that are not references."""
        return len(self.labels) - len(self.references)

    @property
    def has_column(self) -> BoolArray:
        """Whether each level has a column, in code order."""
        mask = np.ones(len(self.labels), dtype=np.bool_)
        mask[list(self.references)] = False
        return mask

    @property
    def levels(self) -> IntArray:
        """Codes of the levels that have a column, in column order."""
        return np.flatnonzero(self.has_column).astype(np.intp)

    @property
    def columns(self) -> tuple[str, ...]:
        """Names of the columns, ``"<name>[<label>]"``, in code order."""
        return tuple(
            f"{self.name}[{label}]"
            for label, present in zip(self.labels, self.has_column, strict=True)
            if present
        )

    def effects(self, coefficients: FloatArray) -> FloatArray:
        """Return the effect of every level: its coefficient, 0 for a reference.

        Parameters
        ----------
        coefficients : numpy.ndarray
            The coefficients of the block's columns, shape ``(width,)``.

        Returns
        -------
        numpy.ndarray
            float64 array of shape ``(n_levels,)``, in code order.
        """
        values = np.asarray(coefficients, dtype=np.float64)
        if values.shape != (self.width,):
            raise ValueError(
                f"block {self.name!r} has {self.width} columns, got coefficients of shape "
                f"{values.shape}"
            )
        effects = np.zeros(len(self.labels), dtype=np.float64)
        effects[self.has_column] = values
        return effects


def design_columns(dense_names: Sequence[str], blocks: Sequence[OneHotBlock]) -> tuple[str, ...]:
    """Return the names of the design columns: the dense block, then each one-hot block.

    Examples
    --------
    >>> from insbench.baselines._sparse import OneHotBlock, design_columns
    >>> design_columns(("intercept", "age"), [OneHotBlock("colour", ("red", "blue"), (0,))])
    ('intercept', 'age', 'colour[blue]')
    """
    return (*dense_names, *(name for block in blocks for name in block.columns))


def _block_starts(dense_width: int, blocks: Sequence[OneHotBlock]) -> list[int]:
    """Design position of the first column of each block, then the number of columns."""
    return [int(start) for start in np.cumsum([dense_width, *(b.width for b in blocks)])]


def linear_predictor(
    dense: FloatArray,
    codes: Sequence[npt.ArrayLike],
    params: FloatArray,
    blocks: Sequence[OneHotBlock],
) -> FloatArray:
    """Return ``eta = F beta + sum_k b_{k, c_k}`` for new policies.

    Parameters
    ----------
    dense : numpy.ndarray
        The dense block of the policies, shape ``(n, p_F)``.
    codes : sequence of array_like
        The codes of the policies in each block, one integer array of shape
        ``(n,)`` per block.
    params : numpy.ndarray
        Coefficients in design order (`SparseFit.params`).
    blocks : sequence of OneHotBlock
        The blocks of the fit.

    Returns
    -------
    numpy.ndarray
        The linear predictor without offset (the log rate), float64 of shape
        ``(n,)``.

    Raises
    ------
    ValueError
        If the shapes do not match, or a code is not a level of its block.

    Examples
    --------
    >>> from insbench.baselines._sparse import OneHotBlock, linear_predictor
    >>> block = OneHotBlock("colour", ("red", "blue"), references=(0,))
    >>> linear_predictor(np.ones((3, 1)), [np.array([0, 1, 1])], np.array([-1.0, 0.5]), [block])
    array([-1. , -0.5, -0.5])
    """
    matrix = np.asarray(dense, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"dense must be a 2-D array, got shape {matrix.shape}")
    blocks = tuple(blocks)
    starts = _block_starts(matrix.shape[1], blocks)
    values = np.asarray(params, dtype=np.float64)
    if values.shape != (starts[-1],):
        raise ValueError(f"params must have shape ({starts[-1]},), got {values.shape}")
    arrays = _check_codes(codes, blocks, matrix.shape[0])
    eta = np.asarray(matrix @ values[: matrix.shape[1]], dtype=np.float64)
    for block, start, level in zip(blocks, starts, arrays, strict=False):
        eta += block.effects(values[start : start + block.width])[level]
    return eta


# --- validation ------------------------------------------------------------------------


def _check_codes(
    codes: Sequence[npt.ArrayLike], blocks: Sequence[OneHotBlock], n: int
) -> list[IntArray]:
    """Return the codes of each block as intp arrays of length `n`, checked against the levels."""
    if isinstance(codes, str | bytes) or not isinstance(codes, Sequence):
        raise TypeError(f"codes must be a sequence of integer arrays, got {type(codes).__name__}")
    if len(codes) != len(blocks):
        raise ValueError(f"there are {len(blocks)} blocks but {len(codes)} arrays of codes")
    arrays = []
    for block, values in zip(blocks, codes, strict=True):
        array = np.asarray(values)
        if array.dtype.kind not in "iu":
            raise TypeError(f"codes of block {block.name!r} must be integers, got {array.dtype}")
        if array.shape != (n,):
            raise ValueError(
                f"codes of block {block.name!r} must have shape ({n},), got {array.shape}"
            )
        if n and (int(array.min()) < 0 or int(array.max()) >= block.n_levels):
            raise ValueError(
                f"codes of block {block.name!r} must lie in 0 to {block.n_levels - 1}, got "
                f"values from {int(array.min())} to {int(array.max())}"
            )
        arrays.append(array.astype(np.intp, copy=False))
    return arrays


def _check_vector(name: str, values: npt.ArrayLike, n: int, *, positive: bool) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {array.shape}")
    bad = ~np.isfinite(array) | ((array <= 0.0) if positive else (array < 0.0))
    if bad.any():
        kind = "finite and > 0" if positive else "finite and >= 0"
        raise ValueError(
            f"{name} must be {kind}; {int(np.count_nonzero(bad)):,} values are not "
            f"(first at row {int(np.argmax(bad))})"
        )
    return array


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


# --- step 1 to 5: the problem ----------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Layout:
    """The fitted design as a dense block and one-hot blocks, for `_weighted_gram`.

    Read from the CSR design of a problem once (`SparseProblem._layout`).
    The fitted dense columns are the first ``f`` fitted columns (`fitted` is
    ascending and the dense block comes first in the design); the others are
    the fitted columns of the blocks, each block's contiguous.
    """

    dense: FloatArray
    """The ``f`` fitted dense columns on the kept policies, C order, shape ``(n_fit, f)``."""

    indicators: Any
    """The other fitted columns, transposed: a ``(q - f, n_fit)`` CSC array of ones.

    CSC, so that its product with a dense ``(n_fit, f)`` array runs over the
    policies in order (scipy's ``csc_matvecs``): about 5 times faster than
    the CSR form, which reads the rows of the dense array out of order.
    """

    spans: tuple[slice, ...]
    """Positions among the fitted columns of each block that has fitted columns."""

    codes: tuple[IntArray, ...]
    """Per such block, the column of every kept policy: 1 + its place in the span, 0 for none.

    0 for a reference level and a level whose column is not fitted
    (dropped or dependent).
    """


@dataclass(frozen=True, eq=False)
class SparseProblem:
    """The outcome of steps 1-5: the kept policies and columns, ready for Newton's method.

    Built by `prepare_problem`; `fit_problem` fits it, once or with several
    penalties. Positions of design columns count the dense block first, then
    the blocks in order (`columns`).
    """

    model: str
    """Name of the model, for messages."""

    dense_names: tuple[str, ...]
    blocks: tuple[OneHotBlock, ...]

    kept: BoolArray
    """Whether each training policy is in the fit, shape ``(n,)`` (step 2 leaves some out)."""

    without_claims: BoolArray
    """Design columns dropped by step 2 (D-045), shape ``(p,)``."""

    empty: BoolArray
    """Design columns dropped by step 3 (zero on every kept policy), shape ``(p,)``."""

    dependent: BoolArray
    """Design columns dropped by step 5 (outside the pivoted rank), shape ``(p,)``."""

    fitted: IntArray
    """Design positions of the columns in the fit, ascending, shape ``(q,)``."""

    design: Any
    """The design on the kept policies and the fitted columns: a ``(n_fit, q)`` CSR array."""

    transposed: Any
    """Its transpose, a ``(q, n_fit)`` CSR array."""

    counts: FloatArray
    """Claim counts of the kept policies."""

    exposure: FloatArray
    """Exposures of the kept policies."""

    @property
    def columns(self) -> tuple[str, ...]:
        """Names of the design columns."""
        return design_columns(self.dense_names, self.blocks)

    @property
    def n_policies(self) -> int:
        """Number of training policies, kept or not."""
        return int(self.kept.size)

    @property
    def n_fit(self) -> int:
        """Number of policies in the fit."""
        return int(self.counts.size)

    @property
    def penalised(self) -> bool:
        """Whether a block carries a penalty (then the fits have no covariance)."""
        return any(block.penalised for block in self.blocks)

    def block_columns(self, index: int) -> slice:
        """Return the design positions of the columns of block `index`."""
        starts = _block_starts(len(self.dense_names), self.blocks)
        return slice(starts[index], starts[index + 1])

    def fitted_block(self, index: int) -> slice:
        """Return the positions among the fitted columns of the fitted columns of block `index`.

        A block's columns are contiguous in the design and `fitted` is
        ascending, so they are contiguous among the fitted columns too. For a
        penalised block every column is fitted; these are then the rows and
        columns of the block in `hessian_inverse`.
        """
        block = self.block_columns(index)
        first, last = np.searchsorted(self.fitted, [block.start, block.stop])
        return slice(int(first), int(last))

    @functools.cached_property
    def _layout(self) -> _Layout:
        """The block structure of `design`, read on first use and kept (`_layout_of`)."""
        return _layout_of(self)


def _layout_of(problem: SparseProblem) -> _Layout:
    """Read the dense block and the one-hot blocks of the fitted design from its CSR form."""
    transposed = problem.transposed
    width = int(np.searchsorted(problem.fitted, len(problem.dense_names)))
    dense = np.ascontiguousarray(problem.design[:, :width].toarray(), dtype=np.float64)
    spans = []
    codes = []
    for index in range(len(problem.blocks)):
        span = problem.fitted_block(index)
        if span.stop == span.start:
            continue
        first, last = int(transposed.indptr[span.start]), int(transposed.indptr[span.stop])
        column = np.zeros(problem.n_fit, dtype=np.intp)
        column[transposed.indices[first:last]] = np.repeat(
            np.arange(1, span.stop - span.start + 1, dtype=np.intp),
            np.diff(transposed.indptr[span.start : span.stop + 1]),
        )
        # `_assemble` gives every policy at most one column per block, with the value 1.
        one_hot = bool((transposed.data[first:last] == 1.0).all())
        if not one_hot or int(np.count_nonzero(column)) != last - first:  # pragma: no cover
            raise AssertionError(f"the columns of block {index} are not one-hot")
        spans.append(span)
        codes.append(column)
    return _Layout(
        dense=dense,
        indicators=sparse.csr_array(problem.design[:, width:]).T,
        spans=tuple(spans),
        codes=tuple(codes),
    )


def _assemble(
    dense: FloatArray,
    dense_position: IntArray,
    codes: Sequence[IntArray],
    level_position: Sequence[IntArray],
    width: int,
) -> Any:
    """Return the CSR design of the given columns on the given policies.

    A dense column ``j`` goes to column ``dense_position[j]`` and the
    indicator of level ``l`` of block ``k`` to ``level_position[k][l]``; -1
    leaves it out. Positions increase in design order, so every row is
    filled in increasing column order and the result is canonical (sorted
    indices, no duplicates) without coordinate lists. Zeros are not stored.
    """
    rows = dense.shape[0]
    present = np.flatnonzero(dense_position >= 0)
    n_slots = present.size + len(codes)
    index = np.int32 if max(rows * n_slots, width) < np.iinfo(np.int32).max else np.int64
    cols = np.empty((rows, n_slots), dtype=index)
    vals = np.empty((rows, n_slots), dtype=np.float64)
    cols[:, : present.size] = dense_position[present]
    vals[:, : present.size] = dense[:, present]
    for slot, (level, position) in enumerate(
        zip(codes, level_position, strict=True), start=present.size
    ):
        cols[:, slot] = position[level]
        vals[:, slot] = 1.0
    keep = (cols >= 0) & (vals != 0.0)
    indptr = np.zeros(rows + 1, dtype=index)
    np.cumsum(np.count_nonzero(keep, axis=1), out=indptr[1:])
    indices, data = cols[keep], vals[keep]
    del cols, vals
    return sparse.csr_array((data, indices, indptr), shape=(rows, width))


def _positions(selected: BoolArray) -> IntArray:
    """Column of each selected design column in a matrix of the selected ones; -1 elsewhere."""
    position = np.full(selected.size, -1, dtype=np.intp)
    position[selected] = np.arange(int(np.count_nonzero(selected)), dtype=np.intp)
    return position


def _matrix_of(
    selected: BoolArray,
    dense: FloatArray,
    codes: Sequence[IntArray],
    blocks: Sequence[OneHotBlock],
    starts: Sequence[int],
) -> Any:
    """Return the CSR design of the selected design columns on the rows of `dense` and `codes`."""
    position = _positions(selected)
    level_position = []
    for block, start in zip(blocks, starts, strict=False):
        mapping = np.full(block.n_levels, -1, dtype=np.intp)
        mapping[block.levels] = position[start : start + block.width]
        level_position.append(mapping)
    width = int(np.count_nonzero(selected))
    return _assemble(dense, position[: dense.shape[1]], codes, level_position, width)


def prepare_problem(
    dense: FloatArray,
    codes: Sequence[npt.ArrayLike],
    counts: npt.ArrayLike,
    exposure: npt.ArrayLike,
    *,
    dense_names: Sequence[str],
    blocks: Sequence[OneHotBlock] = (),
    model: str,
    stacklevel: int = 3,
) -> SparseProblem:
    """Run steps 1-5 of the engine: find the policies and columns of the fit.

    Parameters
    ----------
    dense : numpy.ndarray
        The dense block ``F``, finite, shape ``(n, p_F)`` with ``p_F >= 1``;
        its first column is the intercept (every entry 1).
    codes : sequence of array_like
        One integer array of shape ``(n,)`` per block: the level of each
        policy.
    counts : array_like
        Claim counts, finite and ``>= 0``, shape ``(n,)``.
    exposure : array_like
        Exposures, finite and ``> 0``, shape ``(n,)``; the offset is their
        logarithm.
    dense_names : sequence of str
        Names of the ``p_F`` dense columns, for messages.
    blocks : sequence of OneHotBlock, default ()
        The one-hot blocks, in design order.
    model : str
        Name of the model, for messages.
    stacklevel : int, default 3
        As for `warnings.warn`, counted from this function: 3 attributes the
        warning to the caller of the function that called this one (the
        user's call of a model's ``fit``).

    Returns
    -------
    SparseProblem

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the shapes do not match, a value is invalid, there are no claims,
        or ``n_fit <= k`` (no more kept policies than remaining unpenalised
        columns): the Poisson maximum-likelihood estimate generally does not
        exist then.

    Warns
    -----
    RuntimeWarning
        If unpenalised columns are dropped because their training policies
        have no claims (D-045).

    Examples
    --------
    >>> import warnings
    >>> from insbench.baselines._sparse import OneHotBlock, prepare_problem
    >>> block = OneHotBlock("colour", ("red", "green", "blue"), references=(0,))
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     problem = prepare_problem(
    ...         np.ones((6, 1)), [np.array([0, 0, 1, 1, 2, 2])], np.array([1, 0, 2, 1, 0, 0]),
    ...         np.ones(6), dense_names=("intercept",), blocks=[block], model="M",
    ...     )
    >>> print(caught[0].message)  # doctest: +NORMALIZE_WHITESPACE
    M: the training policies of 1 column have no claims (['colour[blue]']), so their
    coefficients have no maximum-likelihood estimate; they are set to 0 (their covariance
    is NaN) and those 2 policies are left out of the fit
    >>> problem.n_fit, problem.kept.tolist(), problem.fitted.tolist()
    (4, [True, True, True, True, False, False], [0, 1])
    """
    if not isinstance(model, str):
        raise TypeError(f"model must be a str, got {type(model).__name__}")
    stacklevel = _check_int("stacklevel", stacklevel, 1)
    matrix = np.asarray(dense, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 1:
        raise ValueError(f"dense must be a 2-D array with at least one column, got {matrix.shape}")
    n, dense_width = matrix.shape
    names = tuple(dense_names)
    if not all(isinstance(name, str) for name in names):
        raise TypeError("dense_names must be str")
    if len(names) != dense_width:
        raise ValueError(
            f"dense_names must name the {dense_width} columns of dense, got {len(names)} names"
        )
    blocks = tuple(blocks)
    if not all(isinstance(block, OneHotBlock) for block in blocks):
        raise TypeError("blocks must be OneHotBlock instances")
    if not np.isfinite(matrix).all():
        raise ValueError("dense must be finite")
    if not (matrix[:, 0] == 1.0).all():
        raise ValueError("the first column of dense must be the intercept: every entry 1")
    levels = _check_codes(codes, blocks, n)
    n_counts = _check_vector("counts", counts, n, positive=False)
    e = _check_vector("exposure", exposure, n, positive=True)

    # Step 1.
    claimed = n_counts > 0.0
    if not bool(claimed.any()):
        raise ValueError(
            f"{model}.fit needs at least one claim: without claims the Poisson "
            "maximum-likelihood estimate does not exist"
        )
    starts = _block_starts(dense_width, blocks)
    width = starts[-1]

    # Step 2: non-negative unpenalised columns whose training policies have no claims.
    nonzero = matrix != 0.0
    dense_nonnegative = (matrix >= 0.0).all(axis=0)
    dense_on_claims = nonzero[claimed].any(axis=0)
    dense_without = nonzero.any(axis=0) & dense_nonnegative & ~dense_on_claims
    left_out = nonzero[:, dense_without].any(axis=1)
    level_claimed = []
    level_without = []
    for block, level in zip(blocks, levels, strict=True):
        claims_at = np.bincount(level[claimed], minlength=block.n_levels)
        without = np.zeros(block.n_levels, dtype=np.bool_)
        if not block.penalised:
            policies_at = np.bincount(level, minlength=block.n_levels)
            without = block.has_column & (policies_at > 0) & (claims_at == 0)
            if without.any():
                left_out |= without[level]
        level_claimed.append(claims_at)
        level_without.append(without)
    kept = ~left_out

    # Step 3: unpenalised columns that are zero on every kept policy.
    dense_empty = ~nonzero[kept].any(axis=0) & ~dense_without
    level_empty = []
    for block, level, without in zip(blocks, levels, level_without, strict=True):
        empty = np.zeros(block.n_levels, dtype=np.bool_)
        if not block.penalised:
            kept_at = np.bincount(level[kept], minlength=block.n_levels)
            empty = block.has_column & ~without & (kept_at == 0)
        level_empty.append(empty)

    without_claims = np.zeros(width, dtype=np.bool_)
    empty_columns = np.zeros(width, dtype=np.bool_)
    unpenalised = np.ones(width, dtype=np.bool_)
    without_claims[:dense_width] = dense_without
    empty_columns[:dense_width] = dense_empty
    for block, start, without, empty in zip(
        blocks, starts, level_without, level_empty, strict=False
    ):
        span = slice(start, start + block.width)
        without_claims[span] = without[block.levels]
        empty_columns[span] = empty[block.levels]
        unpenalised[span] = not block.penalised
    remaining = unpenalised & ~without_claims & ~empty_columns

    # One pass suffices: no left-out policy has a claim, so every remaining non-negative
    # unpenalised column keeps a policy with claims among the kept ones.
    kept_claimed = kept & claimed
    one_pass = not bool(n_counts[left_out].any())
    one_pass &= not bool(
        (remaining[:dense_width] & dense_nonnegative & ~nonzero[kept_claimed].any(axis=0)).any()
    )
    for block, start, claims_at in zip(blocks, starts, level_claimed, strict=False):
        if not block.penalised:
            claims_kept = claims_at[block.levels]
            one_pass &= bool((claims_kept[remaining[start : start + block.width]] > 0).all())
    if not one_pass:  # pragma: no cover - the argument above
        raise AssertionError("one pass of the D-045 rule did not suffice")

    # Step 4.
    n_fit = int(np.count_nonzero(kept))
    k = int(np.count_nonzero(remaining))
    dropped = bool(without_claims.any())
    if n_fit <= k:
        left = f" (after leaving out the {n - n_fit:,} policies of design columns without claims)"
        raise ValueError(
            f"{model}.fit needs more training policies than estimable coefficients, but it "
            f"has {n_fit:,} policies{left if dropped else ''} for {k} coefficients: the "
            "fitted means can then reproduce the counts, and the Poisson maximum-likelihood "
            "estimate generally does not exist"
        )
    if dropped:
        columns = design_columns(names, blocks)
        count = int(np.count_nonzero(without_claims))
        listed = [columns[int(index)] for index in np.flatnonzero(without_claims)[:MAX_NAMES]]
        more = f" and {count - MAX_NAMES:,} more" if count > MAX_NAMES else ""
        covariance = (
            "" if any(block.penalised for block in blocks) else " (their covariance is NaN)"
        )
        noun = "column" if count == 1 else "columns"
        warnings.warn(
            f"{model}: the training policies of {count:,} {noun} have no claims "
            f"({listed}{more}), so their coefficients have no maximum-likelihood estimate; "
            f"they are set to 0{covariance} and those {n - n_fit:,} policies are left out of "
            "the fit",
            RuntimeWarning,
            stacklevel=stacklevel,
        )

    # Step 5: rank of the remaining unpenalised columns on the kept policies.
    kept_dense = matrix[kept] if dropped else matrix
    kept_levels = [level[kept] for level in levels] if dropped else levels
    kept_counts, kept_exposure = n_counts[kept], e[kept]
    unpenalised_matrix = _matrix_of(remaining, kept_dense, kept_levels, blocks, starts)
    unpenalised_transposed = sparse.csr_array(unpenalised_matrix.T)
    gram = _gram(unpenalised_matrix, unpenalised_transposed, kept_exposure)
    remaining_positions = np.flatnonzero(remaining)
    independent = np.zeros(width, dtype=np.bool_)
    independent[remaining_positions[_independent(gram)]] = True
    del gram
    dependent = remaining & ~independent
    in_fit = independent | ~unpenalised  # penalised columns are always fitted
    if bool(np.array_equal(in_fit, remaining)):
        design, transposed = unpenalised_matrix, unpenalised_transposed
    else:
        del unpenalised_matrix, unpenalised_transposed
        design = _matrix_of(in_fit, kept_dense, kept_levels, blocks, starts)
        transposed = sparse.csr_array(design.T)
    return SparseProblem(
        model=model,
        dense_names=names,
        blocks=blocks,
        kept=kept,
        without_claims=without_claims,
        empty=empty_columns,
        dependent=dependent,
        fitted=np.flatnonzero(in_fit).astype(np.intp),
        design=design,
        transposed=transposed,
        counts=kept_counts,
        exposure=kept_exposure,
    )


# --- penalties -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Penalty:
    """The penalty of a block: its rows and columns among the fitted columns, and the matrix."""

    columns: slice
    matrix: Any  # a dense numpy array or a CSR array, exactly symmetric


def _penalties(problem: SparseProblem, penalties: Sequence[Any] | None) -> list[_Penalty]:
    """Check the penalties against the blocks and return them as `_Penalty` terms."""
    blocks = problem.blocks
    given = [None] * len(blocks) if penalties is None else penalties
    if isinstance(given, str | bytes) or not isinstance(given, Sequence):
        raise TypeError(
            f"penalties must be a sequence with one entry per block, got {type(given).__name__}"
        )
    if len(given) != len(blocks):
        raise ValueError(f"there are {len(blocks)} blocks but {len(given)} penalties")
    terms = []
    for index, (block, penalty) in enumerate(zip(blocks, given, strict=True)):
        if not block.penalised:
            if penalty is not None:
                raise ValueError(f"block {block.name!r} is not penalised: its penalty must be None")
            continue
        if penalty is None:
            raise ValueError(f"block {block.name!r} is penalised: it needs a penalty matrix")
        shape = (block.width, block.width)
        if sparse.issparse(penalty):
            matrix = sparse.csr_array(penalty, dtype=np.float64)
            matrix.sum_duplicates()
            values = matrix.data
        elif isinstance(penalty, np.ndarray):
            matrix = values = np.asarray(penalty, dtype=np.float64)
        else:
            raise TypeError(
                f"the penalty of block {block.name!r} must be a numpy array or a scipy sparse "
                f"array, got {type(penalty).__name__}"
            )
        if matrix.shape != shape:
            raise ValueError(
                f"the penalty of block {block.name!r} must have shape {shape}, got {matrix.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"the penalty of block {block.name!r} must be finite")
        difference = abs(matrix - matrix.T)
        asymmetry = float(difference.max()) if values.size else 0.0
        largest = float(np.max(np.abs(values))) if values.size else 0.0
        if asymmetry > SYMMETRY_TOLERANCE * largest:
            raise ValueError(
                f"the penalty of block {block.name!r} must be symmetric: entries differ from "
                f"their transposes by up to {asymmetry:.3g}"
            )
        # Symmetrised exactly, so that every Hessian is exactly symmetric.
        matrix = (matrix + matrix.T) / 2.0
        if sparse.issparse(matrix):
            matrix = sparse.csr_array(matrix)
            matrix.sum_duplicates()
        terms.append(_Penalty(columns=problem.fitted_block(index), matrix=matrix))
    return terms


def _penalty_times(terms: Sequence[_Penalty], vector: FloatArray) -> FloatArray:
    """Return ``P @ vector`` over the fitted columns (0 outside the penalised blocks)."""
    out = np.zeros_like(vector)
    for term in terms:
        out[term.columns] = term.matrix @ vector[term.columns]
    return out


def _weighted_gram(problem: SparseProblem, weight: FloatArray) -> FloatArray:
    """Return ``X' diag(weight) X`` over the fitted columns, dense and exactly symmetric.

    Block by block (`_Layout`), with ``F`` the fitted dense columns, ``Z_k``
    the fitted columns of block ``k`` and ``W = diag(weight)``:

    * ``F' W F`` by BLAS, then ``(G + G') / 2``;
    * ``Z' W F`` for all blocks at once by a sparse-dense product, and its
      transpose;
    * ``Z_k' W Z_k`` is diagonal (a policy has at most one column per block):
      the weight of each column's policies by `numpy.bincount`;
    * ``Z_j' W Z_k`` for ``j < k`` by `numpy.bincount` over the pairs of
      columns of the policies, and its transpose.

    Every entry is a sum of the same products ``weight_i X_ij X_ik`` as in the
    sparse product ``insbench.ceilings._gram(design, transposed, weight)``,
    in another order where ``F`` is involved. Summed in any order, it lies
    within ``gamma_{n+1} sum_i |weight_i X_ij X_ik| <= gamma_{n+1} sqrt(G_jj
    G_kk)`` of the exact sum (``gamma_m = m u / (1 - m u)``, ``u = 2**-53``;
    Higham 2002, §3.1, and Cauchy-Schwarz), so the two assemblies agree to
    ``2 gamma_{n+1} sqrt(G_jj G_kk)``. Measured on the level-3 design
    (160 000 policies): below ``1e-16 sqrt(G_jj G_kk)``; on random designs
    (30-3 000 policies, 1-7 dense columns, 0-3 blocks): up to ``3.6e-15
    sqrt(G_jj G_kk)``, within the bound. Sums over one-hot columns run over
    the policies in order, as in the sparse product. About 10 times faster
    than the sparse product on the level-3 design (160 000 policies, 49
    dense and 2 400 one-hot columns: about 11 ms against 110 ms), which
    spends its time on the products of the dense columns.
    """
    layout = problem._layout
    size = problem.fitted.size
    gram = np.zeros((size, size), dtype=np.float64)
    width = layout.dense.shape[1]
    if width:
        weighted = layout.dense * weight[:, None]
        product = quiet_matmul(weighted.T, layout.dense)  # D-194
        gram[:width, :width] = (product + product.T) / 2.0
        if size > width:
            cross = np.asarray(layout.indicators @ weighted, dtype=np.float64)
            gram[width:, :width] = cross
            gram[:width, width:] = cross.T
    for index, (span, codes) in enumerate(zip(layout.spans, layout.codes, strict=True)):
        levels = span.stop - span.start
        positions = np.arange(span.start, span.stop)
        gram[positions, positions] = np.bincount(codes, weights=weight, minlength=levels + 1)[1:]
        for other, other_codes in zip(
            layout.spans[index + 1 :], layout.codes[index + 1 :], strict=True
        ):
            stride = other.stop - other.start + 1
            pairs = np.bincount(
                codes * stride + other_codes, weights=weight, minlength=(levels + 1) * stride
            ).reshape(levels + 1, stride)[1:, 1:]
            gram[span, other] = pairs
            gram[other, span] = pairs.T
    return gram


def _hessian(problem: SparseProblem, terms: Sequence[_Penalty], mu: FloatArray) -> FloatArray:
    """Return ``X' diag(mu) X + P`` over the fitted columns, dense and exactly symmetric."""
    hessian = _weighted_gram(problem, mu)
    for term in terms:
        offset = term.columns.start
        if sparse.issparse(term.matrix):
            coo = term.matrix.tocoo()
            hessian[coo.row + offset, coo.col + offset] += coo.data
        else:
            hessian[term.columns, term.columns] += term.matrix
    return hessian


# --- linear algebra --------------------------------------------------------------------


def _solve(hessian: FloatArray, gradient: FloatArray) -> FloatArray:
    """Solve ``hessian @ step = gradient`` for the Newton step (step 7).

    By Cholesky after unit-diagonal scaling. If that fails (a matrix that is
    not positive definite in floating point), the step solves the system on
    the columns kept by ``dpstrf`` of the scaled matrix and is 0 elsewhere;
    columns with a zero diagonal are left out first. A matrix that is not
    finite gives a step of NaN, which no step size accepts.
    """
    if not np.isfinite(hessian).all() or not np.isfinite(gradient).all():
        return np.full(gradient.shape, np.nan)
    diagonal = np.diag(hessian).copy()
    if bool((diagonal > 0.0).all()):
        scale = 1.0 / np.sqrt(diagonal)
        factor, info = lapack.dpotrf(hessian * np.outer(scale, scale), lower=0, clean=0)
        if info == 0:
            solution, _ = lapack.dpotrs(factor, gradient * scale, lower=0)
            return np.asarray(solution * scale, dtype=np.float64)
    step = np.zeros_like(gradient)
    usable = np.flatnonzero(diagonal > 0.0)
    if usable.size == 0:
        return step
    scale = 1.0 / np.sqrt(diagonal[usable])
    unit = hessian[np.ix_(usable, usable)] * np.outer(scale, scale)
    factor, pivots, rank, info = lapack.dpstrf(unit, tol=RANK_TOLERANCE, lower=0)
    if info < 0:  # pragma: no cover - an argument error of the LAPACK call
        raise RuntimeError(f"LAPACK dpstrf failed with info={info}")
    chosen = np.asarray(pivots[:rank], dtype=np.intp) - 1
    upper = factor[:rank, :rank]
    rhs = (gradient[usable] * scale)[chosen]
    within = linalg.solve_triangular(upper, rhs, trans="T", lower=False, check_finite=False)
    solution = linalg.solve_triangular(upper, within, lower=False, check_finite=False)
    step[usable[chosen]] = solution * scale[chosen]
    return step


def _inverse(matrix: FloatArray) -> FloatArray | None:
    """Return the inverse of a symmetric positive definite matrix, or None if it is not one.

    Cholesky factor of the unit-diagonal scaling (LAPACK ``dpotrf``), then
    ``dpotri``; the result is exactly symmetric.
    """
    diagonal = np.diag(matrix).copy()
    if not bool((diagonal > 0.0).all()) or not np.isfinite(matrix).all():
        return None
    scale = 1.0 / np.sqrt(diagonal)
    factor, info = lapack.dpotrf(matrix * np.outer(scale, scale), lower=0, clean=1)
    if info != 0:
        return None
    upper, info = lapack.dpotri(factor, lower=0)
    if info != 0:  # pragma: no cover - dpotri fails only on a singular factor
        return None
    upper = np.triu(upper)
    inverse = upper + np.triu(upper, 1).T
    inverse *= np.outer(scale, scale)
    if not np.isfinite(inverse).all():  # pragma: no cover - overflow of a near-singular inverse
        return None
    return np.asarray(inverse, dtype=np.float64)


# --- step 6 to 9: the fit --------------------------------------------------------------


@dataclass(frozen=True)
class SparseFit:
    """The result of `fit_problem` and `fit_sparse_poisson`."""

    params: FloatArray
    """Coefficients in design order, shape ``(p,)``; 0 for a dropped or dependent column."""

    covariance: FloatArray | None
    """HC0 covariance of `params`, shape ``(p, p)``, for a fit without penalty; else None.

    NaN in the rows and columns of the columns dropped by steps 2, 3 and 5,
    and wholly NaN if the Hessian at the estimate is not positive definite
    in floating point.
    """

    converged: bool
    """Whether Newton's method converged (step 7)."""

    n_iter: int
    """Number of Newton iterations (Hessians solved)."""

    log_likelihood: float
    """The penalised log-likelihood ``L`` of the kept policies at `params`.

    Without the terms that do not depend on the coefficients (``N log e``
    and ``log N!``).
    """


def _start(problem: SparseProblem, start: npt.ArrayLike | None) -> FloatArray:
    """Return the start of Newton's method on the fitted columns (step 6)."""
    width = problem.without_claims.size
    if start is None:
        theta = np.zeros(problem.fitted.size, dtype=np.float64)
        if problem.fitted[0] == 0:  # the intercept, always fitted in practice
            theta[0] = math.log(math.fsum(problem.counts) / math.fsum(problem.exposure))
        return theta
    values = np.asarray(start, dtype=np.float64)
    if values.shape != (width,):
        raise ValueError(f"start must have shape ({width},), got {values.shape}")
    theta = values[problem.fitted].copy()
    if not np.isfinite(theta).all():
        raise ValueError("start must be finite on the fitted columns")
    return theta


@dataclass(frozen=True)
class _Newton:
    theta: FloatArray
    converged: bool
    stalled: bool
    """Whether it stopped because no step size gained (rather than at the iteration limit)."""
    n_iter: int


def _gain(
    size: float,
    change: FloatArray,
    counts: FloatArray,
    mu: FloatArray,
    penalty: tuple[float, float],
) -> float:
    """Return ``G(size)``, the change of the objective for a step of that size.

    Summed term by term with ``expm1``, so it is accurate however small it
    is; `penalty` holds ``(P theta)' delta`` and ``delta' P delta``.
    """
    trial = size * change
    likelihood = float(np.sum(counts * trial - mu * np.expm1(trial)))
    return likelihood - size * penalty[0] - 0.5 * size * size * penalty[1]


def _newton(
    problem: SparseProblem, terms: Sequence[_Penalty], theta: FloatArray, max_iterations: int
) -> _Newton:
    """Newton's method with step halving (step 7), from `theta`."""
    design, transposed = problem.design, problem.transposed
    counts, exposure = problem.counts, problem.exposure
    eta = np.asarray(design @ theta, dtype=np.float64)
    for iteration in range(1, max_iterations + 1):
        mu = exposure * np.exp(eta)
        penalty_theta = _penalty_times(terms, theta)
        objective = float(np.sum(counts * eta - mu)) - 0.5 * float(theta @ penalty_theta)
        gradient = np.asarray(transposed @ (counts - mu), dtype=np.float64) - penalty_theta
        step = _solve(_hessian(problem, terms, mu), gradient)
        change = np.asarray(design @ step, dtype=np.float64)
        if float(np.max(np.abs(change))) < STEP_TOLERANCE:
            return _Newton(theta + step, converged=True, stalled=False, n_iter=iteration)
        penalty = (float(penalty_theta @ step), float(step @ _penalty_times(terms, step)))
        full = _gain(1.0, change, counts, mu, penalty)
        if abs(full) < GAIN_TOLERANCE * (abs(objective) + 1.0):
            if full >= 0.0:
                theta = theta + step
            return _Newton(theta, converged=True, stalled=False, n_iter=iteration)
        size, value = 1.0, full
        for _ in range(_MAX_TRIALS - 1):
            if value >= 0.0:
                break
            size /= 2.0
            value = _gain(size, change, counts, mu, penalty)
        if not value >= 0.0:  # written so that a NaN gain counts as no gain
            return _Newton(theta, converged=False, stalled=True, n_iter=iteration)
        theta = theta + size * step
        eta = np.asarray(design @ theta, dtype=np.float64)
    return _Newton(theta, converged=False, stalled=False, n_iter=max_iterations)


def _robust_covariance(problem: SparseProblem, mu: FloatArray) -> FloatArray:
    """Return the HC0 covariance ``B M B`` over all design columns (step 9)."""
    width = problem.without_claims.size
    covariance = np.full((width, width), np.nan, dtype=np.float64)
    bread = _inverse(_weighted_gram(problem, mu))
    if bread is None:
        return covariance
    meat = _weighted_gram(problem, (problem.counts - mu) ** 2)
    sandwich = quiet_matmul(quiet_matmul(bread, meat), bread)  # D-194
    sandwich = (sandwich + sandwich.T) / 2.0
    if np.isfinite(sandwich).all():
        covariance[np.ix_(problem.fitted, problem.fitted)] = sandwich
    return covariance


def fit_problem(
    problem: SparseProblem,
    penalties: Sequence[Any] | None = None,
    *,
    start: npt.ArrayLike | None = None,
    warn: bool = True,
    max_iterations: int = MAX_ITERATIONS,
    stacklevel: int = 3,
) -> SparseFit:
    """Run steps 6-9 of the engine: fit a prepared problem at given penalties.

    Parameters
    ----------
    problem : SparseProblem
        The result of `prepare_problem`.
    penalties : sequence, optional
        One entry per block, in block order: None for a block without
        penalty, and for a penalised block its penalty ``P_k``, a symmetric
        matrix of shape ``(width, width)`` over the block's columns (a numpy
        array or a scipy sparse array; it is meant to be positive definite,
        which is not checked). Omitted when no block is penalised.
    start : array_like, optional
        Coefficients in design order, shape ``(p,)``, to start from (a warm
        start); only the entries of the fitted columns are read. By default
        the intercept starts at ``log(sum N / sum e)`` of the kept policies
        and every other coefficient at 0.
    warn : bool, default True
        Whether to warn when Newton's method does not converge (step 7) or a
        fitted rate is below ``MIN_RATE_RATIO`` times the overall rate (step
        8). False gives a quiet fit, for the inner fits of ``PoissonGLMM``;
        ``converged`` still reports convergence.
    max_iterations : int, default `MAX_ITERATIONS`
        Newton iterations allowed.
    stacklevel : int, default 3
        As in `prepare_problem`.

    Returns
    -------
    SparseFit
        With a covariance iff no block is penalised.

    Raises
    ------
    TypeError, ValueError
        If an argument is invalid.
    RuntimeError
        If the coefficients are not finite.

    Warns
    -----
    RuntimeWarning
        If `warn` and the estimate may not exist (fitted rates below
        ``MIN_RATE_RATIO`` times the overall rate), or Newton's method did
        not converge.

    Examples
    --------
    A ridge penalty on the block shrinks the effects of the levels towards 0:

    >>> from insbench.baselines._sparse import OneHotBlock, fit_problem, prepare_problem
    >>> block = OneHotBlock("colour", ("red", "green", "blue"), penalised=True)
    >>> problem = prepare_problem(
    ...     np.ones((6, 1)), [np.array([0, 0, 1, 1, 2, 2])], np.array([1, 0, 2, 1, 0, 1]),
    ...     np.ones(6), dense_names=("intercept",), blocks=[block], model="M",
    ... )
    >>> loose = fit_problem(problem, [0.01 * np.eye(3)])
    >>> np.exp(loose.params[1:]).round(2)  # rate ratios of the levels
    array([0.69, 2.07, 0.69])
    >>> tight = fit_problem(problem, [100.0 * np.eye(3)], start=loose.params)  # a warm start
    >>> np.exp(tight.params[1:]).round(2)
    array([0.99, 1.01, 0.99])
    >>> tight.covariance is None, tight.converged
    (True, True)
    """
    if not isinstance(problem, SparseProblem):
        raise TypeError(f"problem must be a SparseProblem, got {type(problem).__name__}")
    if not isinstance(warn, bool):
        raise TypeError(f"warn must be a bool, got {type(warn).__name__}")
    max_iterations = _check_int("max_iterations", max_iterations, 1)
    stacklevel = _check_int("stacklevel", stacklevel, 1)
    terms = _penalties(problem, penalties)
    theta = _start(problem, start)
    with np.errstate(over="ignore", invalid="ignore"):
        result = _newton(problem, terms, theta, max_iterations)
    theta = result.theta
    model = problem.model
    if not np.isfinite(theta).all():  # pragma: no cover - accepted steps keep theta finite
        raise RuntimeError(
            f"{model} could not be fitted: the coefficients are not finite; the training "
            "data may be too small or degenerate for this model"
        )
    eta = np.asarray(problem.design @ theta, dtype=np.float64)
    with np.errstate(over="ignore"):
        rate = np.exp(eta)
    mu = problem.exposure * rate
    penalty_theta = _penalty_times(terms, theta)
    log_likelihood = float(np.sum(problem.counts * eta - mu)) - 0.5 * float(theta @ penalty_theta)
    params = np.zeros(problem.without_claims.size, dtype=np.float64)
    params[problem.fitted] = theta
    covariance = None if problem.penalised else _robust_covariance(problem, mu)
    if warn:
        overall = math.fsum(problem.counts) / math.fsum(problem.exposure)
        vanishing = int(np.count_nonzero(rate < MIN_RATE_RATIO * overall))
        if vanishing:
            warnings.warn(
                f"{model}: the maximum-likelihood estimate may not exist; {vanishing:,} "
                f"training policies have fitted rates below {MIN_RATE_RATIO:g} times the "
                "overall rate, as when the policies of a level or range without claims are "
                "separated from the others. The coefficients, their standard errors and the "
                "predictions for such policies are unreliable",
                RuntimeWarning,
                stacklevel=stacklevel,
            )
        if result.stalled:
            warnings.warn(
                f"{model} did not converge: at Newton iteration {result.n_iter} no step size "
                "increased the log-likelihood; the coefficients are those of the last "
                "iteration",
                RuntimeWarning,
                stacklevel=stacklevel,
            )
        elif not result.converged:
            warnings.warn(
                f"{model} did not converge in {result.n_iter} Newton iterations; the "
                "coefficients are those of the last iteration",
                RuntimeWarning,
                stacklevel=stacklevel,
            )
    return SparseFit(
        params=params,
        covariance=covariance,
        converged=result.converged,
        n_iter=result.n_iter,
        log_likelihood=log_likelihood,
    )


def fit_sparse_poisson(
    dense: FloatArray,
    codes: Sequence[npt.ArrayLike],
    counts: npt.ArrayLike,
    exposure: npt.ArrayLike,
    *,
    dense_names: Sequence[str],
    blocks: Sequence[OneHotBlock] = (),
    model: str,
    penalties: Sequence[Any] | None = None,
    max_iterations: int = MAX_ITERATIONS,
    stacklevel: int = 3,
) -> SparseFit:
    """Fit the penalised Poisson regression: `prepare_problem`, then `fit_problem`.

    The arguments are those of the two functions; warnings follow the
    defaults (`fit_problem` with ``warn=True``), and `stacklevel` counts
    from this function.

    Returns
    -------
    SparseFit

    Examples
    --------
    The rate of the reference level red, then the rate ratios of green and blue:

    >>> from insbench.baselines._sparse import OneHotBlock, fit_sparse_poisson
    >>> block = OneHotBlock("colour", ("red", "green", "blue"), references=(0,))
    >>> fit = fit_sparse_poisson(
    ...     np.ones((6, 1)), [np.array([0, 0, 1, 1, 2, 2])], np.array([1, 0, 2, 1, 0, 1]),
    ...     np.ones(6), dense_names=("intercept",), blocks=[block], model="M",
    ... )
    >>> np.exp(fit.params).round(10), fit.converged
    (array([0.5, 3. , 1. ]), True)
    >>> np.sqrt(np.diag(fit.covariance)).round(4)  # HC0 standard errors
    array([0.7071, 0.7454, 1.    ])
    """
    stacklevel = _check_int("stacklevel", stacklevel, 1)
    problem = prepare_problem(
        dense,
        codes,
        counts,
        exposure,
        dense_names=dense_names,
        blocks=blocks,
        model=model,
        stacklevel=stacklevel + 1,
    )
    return fit_problem(problem, penalties, max_iterations=max_iterations, stacklevel=stacklevel + 1)


def hessian_inverse(
    problem: SparseProblem, fit: SparseFit, penalties: Sequence[Any] | None = None
) -> FloatArray:
    """Return the inverse of the penalised Hessian ``H`` at a fit, over the fitted columns.

    ``H = X' diag(mu) X + P`` at ``fit.params`` on the kept policies; its
    inverse comes from the Cholesky factor of the unit-diagonal scaling
    (LAPACK ``dpotrf`` and ``dpotri``), as the generalised Fellner-Schall
    updates of ``PoissonGLMM`` need (spec §12.10). Row and column ``j``
    belong to design column ``problem.fitted[j]``; `SparseProblem.fitted_block`
    gives the rows of a penalised block.

    Parameters
    ----------
    problem : SparseProblem
        The problem that was fitted.
    fit : SparseFit
        A fit of it.
    penalties : sequence, optional
        The penalties of the fit, as for `fit_problem`.

    Returns
    -------
    numpy.ndarray
        Exactly symmetric float64 array of shape ``(q, q)``.

    Raises
    ------
    RuntimeError
        If ``H`` is not positive definite in floating point.

    Examples
    --------
    >>> from insbench.baselines._sparse import (
    ...     OneHotBlock, fit_problem, hessian_inverse, prepare_problem,
    ... )
    >>> block = OneHotBlock("colour", ("red", "green", "blue"), penalised=True)
    >>> problem = prepare_problem(
    ...     np.ones((6, 1)), [np.array([0, 0, 1, 1, 2, 2])], np.array([1, 0, 2, 1, 0, 1]),
    ...     np.ones(6), dense_names=("intercept",), blocks=[block], model="M",
    ... )
    >>> fit = fit_problem(problem, [2.0 * np.eye(3)])
    >>> inverse = hessian_inverse(problem, fit, [2.0 * np.eye(3)])
    >>> rows = problem.fitted_block(0)
    >>> inverse.shape, rows, bool(np.trace(inverse[rows, rows]) > 0.0)
    ((4, 4), slice(1, 4, None), True)
    """
    if not isinstance(fit, SparseFit):
        raise TypeError(f"fit must be a SparseFit, got {type(fit).__name__}")
    terms = _penalties(problem, penalties)
    width = problem.without_claims.size
    if fit.params.shape != (width,):
        raise ValueError(f"fit.params must have shape ({width},), got {fit.params.shape}")
    theta = fit.params[problem.fitted]
    with np.errstate(over="ignore"):
        mu = problem.exposure * np.exp(np.asarray(problem.design @ theta, dtype=np.float64))
    inverse = _inverse(_hessian(problem, terms, mu))
    if inverse is None:
        raise RuntimeError(
            f"{problem.model}: the penalised Hessian is not positive definite at the estimate"
        )
    return inverse
