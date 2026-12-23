"""Poisson GLMM: random effects for the high-cardinality columns (spec §12.10, D-100).

`PoissonGLMM` is the Poisson GLM of `insbench.baselines.PoissonGLM` with the
high-cardinality ("hc") columns ``vehicle_model`` and ``postcode`` as random
effects instead of free one-hot coefficients:

* the *fixed part* is the v0.2 design of `PoissonGLM` (`_LinearDesign`: the
  39 columns of the linear design, brand and region one-hot included, then
  the extra numeric columns), unpenalised;
* a vehicle model gets an effect ``b_m ~ N(0, 1 / lambda_m)``, independent
  across models: shrinkage towards the fixed effect of its brand
  (credibility; Ohlsson and Johansson 2010, ch. 4);
* the postcode effects have the precision ``lambda_s L_G + lambda_n I``, with
  ``L_G`` the Laplacian of the rook graph of the postcode grid
  (`insbench.geography.postcode_table`): a proper conditional
  autoregressive prior of Leroux type (Leroux, Lei and Breslow 2000), which
  shrinks a postcode towards its neighbours and the fixed effect of its
  region. With ``spatial=False`` the precision is ``lambda_n I``.

The fit at fixed penalties ("inner fit") is the sparse Newton engine
(`insbench.baselines._sparse`) with the random-effect blocks as penalised
one-hot blocks. The penalties maximise the Laplace-approximate marginal
likelihood (empirical Bayes) through the generalised Fellner-Schall update
of Wood and Fasiolo (2017, Biometrics 73, 1071-1081),

``lambda_j <- lambda_j (tr(S^-1 S_j) - tr(H^-1 S_j)) / (b' S_j b)``,

with ``S`` the precision of the random effects, ``S_j`` its derivative in
``lambda_j``, ``H`` the penalised Hessian of the converged inner fit and
``b`` its random effects. The traces come from the blocks of ``H^-1`` and,
for the spatial block, the eigenvalues of ``L_G`` (computed once per number
of postcodes and cached). The update is deterministic: no cross-validation
and no random numbers.

Data defects (spec §13.9, D-127, D-141): the fixed part follows the rules of
`PoissonGLM` (`insbench.baselines._defects`, wrapped by
`insbench.baselines._regression.DefectDesign`: invalid values made missing,
imputation, missing indicators), a policy whose ``vehicle_model`` or
``postcode`` is missing gets ``b = 0`` in that block (`_random_effect_block`),
and the offset is ``log(min(exposure, 1))``. On data without defects the fit
is that of v0.3, bit for bit.
"""

import functools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import linalg, sparse

from insbench.baselines._base import (
    FloatArray,
    check_column_names,
    check_dataset,
    check_training_data,
    extra_numeric_columns,
    not_fitted,
    rate_from_log,
    training_arrays,
)
from insbench.baselines._defects import learn_rules
from insbench.baselines._highcard import HighCardinalityColumn, learn_columns
from insbench.baselines._regression import DefectDesign
from insbench.baselines._sparse import (
    OneHotBlock,
    SparseFit,
    SparseProblem,
    fit_problem,
    hessian_inverse,
    prepare_problem,
)
from insbench.baselines.glm import _LinearDesign
from insbench.geography import postcode_table
from insbench.task import Dataset

__all__ = [
    "MAX_UPDATES",
    "NUGGET_BOUNDS",
    "PENALTY_BOUNDS",
    "START_PENALTY",
    "UPDATE_TOLERANCE",
    "PoissonGLMM",
]

IntArray = npt.NDArray[np.intp]

_MISSING_LABEL: Final = "<missing>"
"""Label of the extra level without a column that a missing hc value is given at fit."""

MAX_UPDATES: Final = 200
"""Penalty updates allowed before `PoissonGLMM.fit` stops without converging."""

UPDATE_TOLERANCE: Final = 0.01
"""The updates converge when no penalty changes its logarithm by this much or more."""

START_PENALTY: Final = 1.0 / 0.3**2
"""Start of every penalty: the precision of an effect with standard deviation 0.3."""

PENALTY_BOUNDS: Final[tuple[float, float]] = (1e-2, 1e8)
"""Bounds of ``lambda_m``, ``lambda_s``, and of ``lambda_n`` when ``spatial=False``."""

NUGGET_BOUNDS: Final[tuple[float, float]] = (1.0, 1e8)
"""Bounds of ``lambda_n``, the properness weight of the spatial prior, when ``spatial=True``.

Without the lower bound, empirical Bayes drives ``lambda_n`` towards 0 on
smooth fields and does not converge; the bound caps the prior variance of
the smoothest modes at 1, harmless for effects with a standard deviation of
about 0.2 (spec §12.10).
"""


# --- the postcode grid -----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Grid:
    """The rook graph of the postcodes of ``postcode_table(n)``.

    Two postcodes are neighbours iff ``|col - col'| + |row - row'| == 1``.
    The arrays are read-only and indexed by postcode code.
    """

    first: IntArray
    """The smaller code of every edge; the edges are sorted by (first, second)."""

    second: IntArray
    """The larger code of every edge."""

    degree: FloatArray
    """Number of neighbours of every postcode."""

    laplacian: Any
    """``L_G = D_G - A_G``, a CSR array of shape ``(n, n)``."""


@functools.lru_cache(maxsize=8)
def _grid(n_postcodes: int) -> _Grid:
    """Return the rook graph of the grid of `n_postcodes` postcodes (cached)."""
    table = postcode_table(n_postcodes)
    col = table["col"].to_numpy(dtype=np.int64)
    row = table["row"].to_numpy(dtype=np.int64)
    a, b = col - int(col.min()), row - int(row.min())
    # One empty row and column of padding, so that a step east or north never wraps.
    cell = np.full((int(a.max()) + 2, int(b.max()) + 2), -1, dtype=np.intp)
    codes = np.arange(n_postcodes, dtype=np.intp)
    cell[a, b] = codes
    east, north = cell[a + 1, b], cell[a, b + 1]
    u = np.concatenate((codes[east >= 0], codes[north >= 0]))
    v = np.concatenate((east[east >= 0], north[north >= 0]))
    first, second = np.minimum(u, v), np.maximum(u, v)
    order = np.lexsort((second, first))
    first, second = first[order], second[order]
    degree = np.asarray(
        np.bincount(first, minlength=n_postcodes) + np.bincount(second, minlength=n_postcodes),
        dtype=np.float64,
    )
    ones = np.ones(first.size, dtype=np.float64)
    upper = sparse.csr_array((ones, (first, second)), shape=(n_postcodes, n_postcodes))
    laplacian = sparse.csr_array(
        sparse.diags_array(degree, format="csr") - upper - upper.T, dtype=np.float64
    )
    laplacian.sort_indices()
    for array in (first, second, degree):
        array.setflags(write=False)
    return _Grid(first=first, second=second, degree=degree, laplacian=laplacian)


@functools.lru_cache(maxsize=8)
def _laplacian_eigenvalues(n_postcodes: int) -> FloatArray:
    """Return the eigenvalues ``omega_r`` of ``L_G``, ascending (cached).

    ``eigvalsh`` of the dense Laplacian: the country is a digital disc, so
    there is no closed-form spectrum. Negative rounding errors (the zero
    eigenvalue of the connected graph) are set to 0.
    """
    dense = _grid(n_postcodes).laplacian.toarray()
    values = np.maximum(linalg.eigvalsh(dense, overwrite_a=True, check_finite=False), 0.0)
    values = np.asarray(values, dtype=np.float64)
    values.setflags(write=False)
    return values


# --- the random effects and their penalties --------------------------------------------


@dataclass(frozen=True, eq=False)
class _RandomEffect:
    """A random-effect block: an hc column and its prior (iid, or the CAR of the grid)."""

    column: HighCardinalityColumn
    grid: _Grid | None
    """The postcode grid for the spatial prior; None for independent effects."""

    @property
    def n_penalties(self) -> int:
        """Number of penalties: ``(lambda_s, lambda_n)`` when spatial, else one."""
        return 1 if self.grid is None else 2

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]:
        """Bounds of the block's penalties, in their order."""
        if self.grid is None:
            return (PENALTY_BOUNDS,)
        return (PENALTY_BOUNDS, NUGGET_BOUNDS)

    def precision(self, penalties: Sequence[float]) -> Any:
        """Return ``lambda I``, or ``lambda_s L_G + lambda_n I`` when spatial, as a CSR array."""
        identity = sparse.eye_array(self.column.n_levels, format="csr", dtype=np.float64)
        if self.grid is None:
            return identity * penalties[0]
        return sparse.csr_array(self.grid.laplacian * penalties[0] + identity * penalties[1])


def _random_effect_block(
    column: HighCardinalityColumn, codes: npt.ArrayLike
) -> tuple[OneHotBlock, IntArray]:
    """Return the penalised block of an hc column and the codes the engine reads at fit.

    Every level of the category list has a column (no reference level). A
    policy whose level is missing (code -1, rule 3 of spec §13.9) gets
    ``b = 0``, so that its brand's or region's fixed effect remains: the
    block gains one more level, ``_MISSING_LABEL``, which is a reference
    without a column, and the policy gets its code ``column.n_levels``, so
    that its row of the block is zero. The columns, the penalty and the
    effects of the levels are unchanged. Without a missing value the block
    and the codes are those of v0.3.

    Parameters
    ----------
    column : HighCardinalityColumn
        The hc column.
    codes : array_like
        Its training codes (`HighCardinalityColumn.codes` with
        ``missing=True``): from 0 to ``column.n_levels - 1``, -1 if missing.

    Returns
    -------
    block : OneHotBlock
        The penalised block, ``column.n_levels`` columns.
    codes : numpy.ndarray
        The codes for `insbench.baselines._sparse.prepare_problem`.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.baselines._highcard import high_cardinality_column
    >>> from insbench.baselines.glmm import _random_effect_block
    >>> column = high_cardinality_column("vehicle_model", 24)
    >>> block, codes = _random_effect_block(column, np.array([3, -1, 23]))
    >>> block.width, block.references, codes.tolist()
    (24, (24,), [3, 24, 23])
    >>> _random_effect_block(column, np.array([3, 0]))[0].references
    ()
    """
    levels = np.asarray(codes, dtype=np.intp)
    missing = levels < 0
    if not bool(missing.any()):
        return OneHotBlock(column.name, column.labels, penalised=True), levels
    n_levels = column.n_levels
    block = OneHotBlock(
        column.name,
        (*column.labels, _MISSING_LABEL),
        references=(n_levels,),
        penalised=True,
    )
    return block, np.where(missing, n_levels, levels)


def _updated(
    value: float, numerator: float, denominator: float, bounds: tuple[float, float]
) -> float:
    """Return the generalised Fellner-Schall update of one penalty, within its bounds.

    ``value * numerator / denominator``, clipped to `bounds`; the upper bound
    when the numerator is not positive or the denominator is 0 (the data
    carry no information on the block, or its effects are all 0).
    """
    low, high = bounds
    if not (numerator > 0.0 and denominator > 0.0):
        return high
    return min(max(value * numerator / denominator, low), high)


def _update(
    problem: SparseProblem,
    fit: SparseFit,
    effects: Sequence[_RandomEffect],
    penalties: Sequence[float],
    matrices: Sequence[Any],
) -> tuple[float, ...]:
    """Return the penalties after one generalised Fellner-Schall update from `fit`.

    All penalties are updated together from the same fit. ``H^-1`` comes from
    the Cholesky factor of the penalised Hessian at the estimate
    (`insbench.baselines._sparse.hessian_inverse`).
    """
    inverse = hessian_inverse(problem, fit, matrices)
    diagonal = np.diag(inverse)
    new: list[float] = []
    slot = 0
    for index, effect in enumerate(effects):
        rows = problem.fitted_block(index)
        b = fit.params[problem.block_columns(index)]
        trace = float(np.sum(diagonal[rows]))  # tr(H^-1 S_j) for S_j = I
        squares = float(b @ b)
        if effect.grid is None:
            penalty, levels = penalties[slot], effect.column.n_levels
            new.append(_updated(penalty, levels / penalty - trace, squares, effect.bounds[0]))
        else:
            grid = effect.grid
            smooth, nugget = penalties[slot : slot + 2]
            omega = _laplacian_eigenvalues(effect.column.n_levels)
            prior = 1.0 / (smooth * omega + nugget)  # eigenvalues of S^-1
            first, second = grid.first + rows.start, grid.second + rows.start
            graph_trace = float(np.sum(grid.degree * diagonal[rows])) - 2.0 * float(
                np.sum(inverse[first, second])
            )  # tr(H^-1 L_G)
            jumps = float(np.sum((b[grid.first] - b[grid.second]) ** 2))  # b' L_G b
            new.append(
                _updated(
                    smooth, float(np.sum(omega * prior)) - graph_trace, jumps, effect.bounds[0]
                )
            )
            new.append(_updated(nugget, float(np.sum(prior)) - trace, squares, effect.bounds[1]))
        slot += effect.n_penalties
    return tuple(new)


def _matrices(effects: Sequence[_RandomEffect], penalties: Sequence[float]) -> list[Any]:
    """Return the precision matrix of every block at the given penalties, in block order."""
    out = []
    slot = 0
    for effect in effects:
        out.append(effect.precision(penalties[slot : slot + effect.n_penalties]))
        slot += effect.n_penalties
    return out


# --- the fit ---------------------------------------------------------------------------


def _fixed_design(
    X: pd.DataFrame,  # noqa: N803
    counts: FloatArray,
    exposure: FloatArray,
    model: str,
) -> DefectDesign:
    """Return the fixed part: `PoissonGLM`'s v0.2 design under the defect rules (spec §13.9).

    The rules are learned on every training policy
    (`insbench.baselines._defects.learn_rules`): imputation values for the
    numeric features (invalid values made missing), the extra numeric
    columns and ``vehicle_brand``, ``fuel`` and ``region``, and the kept
    missing indicators, those of ``vehicle_model`` and ``postcode``
    included. The design is ``_LinearDesign`` on the imputed features
    followed by the indicators (`insbench.baselines._regression.DefectDesign`).
    On data without defects it equals ``_LinearDesign`` of v0.3 in columns
    and values.

    Parameters
    ----------
    X : pandas.DataFrame
        The training features, with string column names.
    counts : numpy.ndarray
        Their claim counts.
    exposure : numpy.ndarray
        Their exposures, capped at 1.
    model : str
        Name of the model, for messages.

    Returns
    -------
    insbench.baselines._regression.DefectDesign
    """
    rules = learn_rules(X, counts, exposure, model=model)
    features, _ = rules.impute(X)
    return DefectDesign(_LinearDesign(extra_numeric_columns(features), model=model), rules)


@dataclass(frozen=True, eq=False)
class _GlmmFit:
    """The fitted state of a `PoissonGLMM`."""

    design: DefectDesign
    """The fixed part: the v0.2 design under the defect rules, then the kept indicators."""

    effects: tuple[_RandomEffect, ...]
    params: FloatArray
    """Coefficients of the fixed part, in the order of ``design.columns``."""

    random_effects: tuple[FloatArray, ...]
    """The effect of every level of each block, in category order."""

    penalties: tuple[float, ...]
    """The final penalties: per block ``lambda_m``, ``(lambda_s, lambda_n)`` or ``lambda_n``."""

    converged: bool
    n_outer: int
    n_iter: int


@dataclass(frozen=True)
class _Estimate:
    """The outcome of the loop of penalty updates and the final inner fit."""

    fit: SparseFit
    penalties: tuple[float, ...]
    converged: bool
    n_outer: int
    n_iter: int


def _estimate(
    problem: SparseProblem, effects: Sequence[_RandomEffect], model: str, stacklevel: int
) -> _Estimate:
    """Run the loop of inner fits and penalty updates, then the final inner fit.

    `stacklevel` counts from this function, as for `warnings.warn`.
    """
    if not effects:  # the fixed part alone: one fit, no update loop
        fit = fit_problem(problem, warn=True, stacklevel=stacklevel + 1)
        return _Estimate(fit, (), fit.converged, n_outer=0, n_iter=fit.n_iter)
    penalties = tuple(START_PENALTY for effect in effects for _ in range(effect.n_penalties))
    matrices = _matrices(effects, penalties)
    fit = fit_problem(problem, matrices, warn=False)  # the cold start of step 6
    n_iter, n_outer = fit.n_iter, 0
    while True:
        new = _update(problem, fit, effects, penalties, matrices)
        n_outer += 1
        change = max(
            abs(math.log(after) - math.log(before))
            for before, after in zip(penalties, new, strict=True)
        )
        penalties, matrices = new, _matrices(effects, new)
        settled = change < UPDATE_TOLERANCE
        if settled or n_outer >= MAX_UPDATES:
            break
        # Inner fits are quiet; one that stops without converging is used as it stands.
        fit = fit_problem(problem, matrices, start=fit.params, warn=False)
        n_iter += fit.n_iter
    if not settled:
        warnings.warn(
            f"{model} did not converge: the penalties still changed by a factor of "
            f"{math.exp(change):.4g} at update {n_outer} (the tolerance is a factor of "
            f"{math.exp(UPDATE_TOLERANCE):.4g}); the estimates are those at the last penalties",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    final = fit_problem(problem, matrices, start=fit.params, warn=True, stacklevel=stacklevel + 1)
    return _Estimate(
        final,
        penalties,
        converged=settled and final.converged,
        n_outer=n_outer,
        n_iter=n_iter + final.n_iter,
    )


class PoissonGLMM:
    """Poisson GLMM: `PoissonGLM` with random effects for vehicle models and postcodes.

    The model is ``claim_count ~ Poisson(exposure * exp(eta))`` with

    ``eta = design @ params + b_vehicle_model[model] + b_postcode[postcode]``.

    *Fixed part.* ``design`` is the design of `PoissonGLM` without
    high-cardinality columns: the linear design of the truth (spec §5.1;
    intercept, the six numeric features after their fixed transforms, and
    one-hot columns of ``vehicle_brand``, ``fuel`` and ``region``), then every
    other numeric column of ``X`` (the noise features ``aux_*``). It is
    unpenalised and handled as in `PoissonGLM`: a column whose training
    policies have no claims is set to 0, its policies are left out of the fit
    (one `RuntimeWarning`), and a column that is zero on every kept policy or
    linearly dependent on the others is set to 0.

    *Random effects*, one block per column ``vehicle_model`` and ``postcode``
    of ``X``, with an effect for every level of the category list (no
    reference level):

    * ``vehicle_model``: ``b_m ~ N(0, 1 / lambda_m)``, independent: a model
      is shrunk towards the fixed effect of its brand, the more the fewer
      claims it has (credibility);
    * ``postcode``, ``spatial=True``: the precision ``lambda_s L_G + lambda_n
      I``, with ``L_G`` the Laplacian of the grid of
      `insbench.postcode_table` (two postcodes are neighbours when they share
      an edge): a proper conditional autoregressive prior of
      Leroux type, which shrinks a postcode towards its neighbours and the
      fixed effect of its region. With ``spatial=False``: ``b_p ~ N(0, 1 /
      lambda_n)``, independent, like the vehicle models.

    Levels without training claims are not dropped: their effects are shrunk,
    and a level without training policies gets its penalised estimate, 0 (its
    parent's fixed effect) for independent effects and ``lambda_s sum_{q ~ p}
    b_q / (lambda_s deg_p + lambda_n)``, the average of its neighbours shrunk
    towards 0, in the spatial block.

    *Penalties.* The penalties maximise the Laplace-approximate marginal
    likelihood (empirical Bayes) by the generalised Fellner-Schall update
    (Wood and Fasiolo 2017). They start at ``1 / 0.3**2``; ``lambda_m`` and
    ``lambda_s`` stay within ``[1e-2, 1e8]``, ``lambda_n`` within ``[1,
    1e8]`` when spatial and ``[1e-2, 1e8]`` otherwise. Each update follows a
    penalised Newton fit at the current penalties, warm-started from the
    previous one; the updates stop when no penalty changes by 1 % or more on
    the log scale, after at most 200 updates. A final fit at the last
    penalties gives the estimates. No cross-validation and no random numbers
    are involved, so the fit is deterministic.

    Without a column ``vehicle_model`` or ``postcode`` it fits the fixed part
    alone, by maximum likelihood, and agrees with `PoissonGLM` to rounding.

    *Data defects* (spec §13.9, D-127). Missing and invalid values and recorded
    exposures above 1 are handled as in `PoissonGLM`, by rules that act only on
    a cell or row with a defect, so on data without defects they change
    nothing. In the fixed part, a numeric feature outside its logical range
    (the ranges are listed at `PoissonGLM`) is treated as missing; a missing
    numeric value is imputed with the lower median of the valid training
    values, a missing ``vehicle_brand``, ``fuel`` or ``region`` with its
    training mode weighted by ``min(exposure, 1)``; and the fixed part gains,
    at its end, an indicator column ``missing[<column>]`` for each column with
    missing training values (columns missing on the same policies share one,
    named after the first; one whose policies have no claim is left out). A
    missing ``vehicle_model`` or ``postcode`` is not imputed: the policy gets
    no random effect in that block (``b = 0``), so its brand's or region's
    fixed effect remains, at fit and at predict. The rules never warn, and a
    label outside its category list still raises ``ValueError``.

    The exposure is the offset ``log(min(exposure, 1))`` when fitting: a
    recorded exposure above 1 is read as 1. `predict` returns annual
    frequencies and does not use the exposure. The model needs only the
    core dependencies (numpy, scipy, pandas). It predicts the claim
    frequency only.

    Parameters
    ----------
    spatial : bool, default True
        Whether the postcode effects have the spatial (CAR) prior; False gives
        independent postcode effects. Without a ``postcode`` column it has no
        effect.

    Raises
    ------
    TypeError
        If `spatial` is not a bool.

    See Also
    --------
    PoissonGLM : The fixed part alone, or with one free coefficient per level
        of ``vehicle_model`` and ``postcode`` (the flat GLM).

    Notes
    -----
    The columns ``vehicle_model`` and ``postcode`` must be pandas
    ``Categorical`` columns with the category list of a task that has as many
    levels (task data always qualify): the vehicle models ``B01-001``,
    ``B01-002``, ... brand by brand, or the ``postcode`` column of
    `insbench.postcode_table`. The brand of a model, the region and the
    neighbours of a postcode follow from these labels. A missing value takes
    its parent's effect (see above), and at predict a column must have exactly
    the categories seen at fit.

    Each penalty update solves for the inverse of the penalised Hessian, about
    ``p**3`` operations for ``p`` coefficients, and the spatial prior needs
    the eigenvalues of ``L_G`` once per number of postcodes and process (well
    below a second at 2000 postcodes, about 8 s at 5000). The model has no
    covariance attribute.

    The updates converge slowly when a block has (almost) no variance, as for
    a column that does not affect the claims: its penalty then grows by
    small steps towards its upper bound, and the fit may stop after 200
    updates with a `RuntimeWarning`. The estimates are then shrunk almost to
    0 and the predictions barely differ from those at the bound.

    References
    ----------
    Leroux, B. G., Lei, X. and Breslow, N. (2000). Estimation of disease rates
    in small areas: a new mixed model for spatial dependence. In *Statistical
    Models in Epidemiology, the Environment, and Clinical Trials*, 179-191.

    Ohlsson, E. and Johansson, B. (2010). *Non-Life Insurance Pricing with
    Generalized Linear Models*, chapter 4. Springer.

    Wood, S. N. and Fasiolo, M. (2017). A generalized Fellner-Schall method
    for smoothing parameter optimization with application to Tweedie location,
    scale and shape models. *Biometrics* 73, 1071-1081.

    Examples
    --------
    A portfolio with 48 vehicle models and 200 postcodes, both of which
    affect the claim frequency:

    >>> from insbench import make_task
    >>> from insbench.baselines import PoissonGLMM
    >>> knobs = {
    ...     "n_vehicle_models": 48,
    ...     "vehicle_model_weight": 0.5,
    ...     "n_postcodes": 200,
    ...     "postcode_weight": 0.5,
    ... }
    >>> task = make_task(0, n_policies=20_000, overrides=knobs)
    >>> train, test = task.split()
    >>> model = PoissonGLMM().fit(train)
    >>> model
    PoissonGLMM(spatial=True)
    >>> model.converged, model.n_iter > 0
    (True, True)
    >>> round(task.evaluate(model.predict(test), on=test).score, 1)
    0.7

    The fixed part has the 39 coefficients of the GLM. Each random effect has
    one value per level:

    >>> len(model.columns), len(model.params)
    (39, 39)
    >>> {name: len(effect) for name, effect in model.random_effects.items()}
    {'vehicle_model': 48, 'postcode': 200}

    The variance components say how much the levels differ. The standard
    deviation of the vehicle-model effect is on the log scale:

    >>> list(model.variance_components)
    ['sigma_vehicle_model', 'tau_postcode', 'rho_postcode']
    >>> round(model.variance_components["sigma_vehicle_model"], 1)
    0.4
    """

    def __init__(self, *, spatial: bool = True) -> None:
        if not isinstance(spatial, bool):
            raise TypeError(f"spatial must be a bool, got {type(spatial).__name__}")
        self._spatial = spatial
        self._result: _GlmmFit | None = None

    def __repr__(self) -> str:
        return f"PoissonGLMM(spatial={self._spatial})"

    @property
    def spatial(self) -> bool:
        """Whether the postcode effects have the spatial (CAR) prior."""
        return self._spatial

    def fit(self, data: Dataset) -> Self:
        """Fit the model: the fixed part, the random effects and their penalties.

        Parameters
        ----------
        data : Dataset
            Training data. The exposure enters as the offset
            ``log(min(exposure, 1))``.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`, a column name of ``X`` is not a
            string, or a column ``vehicle_model`` or ``postcode`` is not a
            pandas ``Categorical``.
        ValueError
            If the dataset has no claim counts (an unlabelled part), is empty
            or has no claims, if it has no more policies than estimable
            coefficients of the fixed part (the maximum-likelihood estimate
            does not exist then), if a feature the model uses is absent or has
            no valid training value, if a label is not in its category list, if
            an extra numeric column has an infinite value, or if the categories
            of a column ``vehicle_model`` or ``postcode`` are not the labels of
            its table. Missing and out-of-range values are handled by the
            defect rules (see the class docstring).
        RuntimeError
            If the fit fails numerically.

        Warns
        -----
        RuntimeWarning
            At most once per kind: if columns of the fixed part are set to 0
            because their training policies have no claims (the first 10 are
            named); if the final fit did not converge or has fitted rates
            below ``1e-4`` times the overall rate (the estimate may not
            exist); if the penalties did not converge in 200 updates. See
            `converged`.

        Examples
        --------
        >>> from insbench import make_task
        >>> from insbench.baselines import PoissonGLMM
        >>> knobs = {"n_vehicle_models": 24, "vehicle_model_weight": 0.5}
        >>> task = make_task(0, n_policies=10_000, overrides=knobs)
        >>> train, test = task.split()
        >>> effects = PoissonGLMM().fit(train).random_effects["vehicle_model"]
        >>> effects.index[:3].tolist(), len(effects)
        (['B01-001', 'B01-002', 'B02-001'], 24)

        The effect of a vehicle model is its deviation from its brand, so the
        effects within a brand sum to 0:

        >>> brand = effects.index.str[:3]
        >>> bool((effects.groupby(brand).sum().abs() < 1e-6).all())
        True
        """
        name = type(self).__name__
        dataset = check_training_data(data, f"{name}.fit")
        counts, exposure = training_arrays(dataset, name)  # the exposure capped at 1 (rule 5)
        X = dataset.X  # noqa: N806
        check_column_names(X, name)
        design = _fixed_design(X, counts, exposure, name)
        columns = learn_columns(X, name)
        effects = tuple(
            _RandomEffect(
                column,
                _grid(column.n_levels) if self._spatial and column.name == "postcode" else None,
            )
            for column in columns
        )
        # A missing level gets b = 0 (rule 3 of spec §13.9): see _random_effect_block.
        blocks: list[OneHotBlock] = []
        codes: list[IntArray] = []
        for column in columns:  # a loop over at most two columns
            block, level = _random_effect_block(column, column.codes(X, name, missing=True))
            blocks.append(block)
            codes.append(level)
        problem = prepare_problem(
            design.matrix(X),
            codes,
            counts,
            exposure,
            dense_names=design.columns,
            blocks=blocks,
            model=name,
            stacklevel=3,
        )
        estimate = _estimate(problem, effects, name, stacklevel=3)
        params = estimate.fit.params
        width = len(design.columns)
        self._result = _GlmmFit(
            design=design,
            effects=effects,
            params=params[:width].copy(),
            random_effects=tuple(
                params[problem.block_columns(index)].copy() for index in range(len(effects))
            ),
            penalties=estimate.penalties,
            converged=estimate.converged,
            n_outer=estimate.n_outer,
            n_iter=estimate.n_iter,
        )
        return self

    def predict(self, data: Dataset) -> FloatArray:
        """Predict the annual claim frequency of every policy.

        ``exp(design @ params + b_vehicle_model + b_postcode)``, with the log
        rate clipped to ``[-700, 700]`` so that it stays finite.

        Parameters
        ----------
        data : Dataset
            Policies to predict for. Only ``data.X`` is read: the prediction is
            a rate per unit of exposure and does not depend on the exposure or
            the claim counts of `data`. Missing and out-of-range values are
            imputed with the values learned at fit, and a missing
            ``vehicle_model`` or ``postcode`` has no random effect (the
            defect rules of the class docstring).

        Returns
        -------
        numpy.ndarray
            float64 array of shape ``(len(data),)``, finite and strictly
            positive.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        TypeError
            If `data` is not a `Dataset`, or a column ``vehicle_model`` or
            ``postcode`` that the model uses is not a pandas ``Categorical``.
        ValueError
            If a feature the model uses is absent, a label is not in its
            category list, an extra numeric column has an infinite value, or
            a column ``vehicle_model`` or ``postcode`` does not have exactly
            the categories seen at fit.

        Examples
        --------
        A policy whose vehicle model is not known is predicted at the level of
        its brand. The two predictions differ by the random effect:

        >>> import numpy as np
        >>> from insbench import Dataset, make_task
        >>> from insbench.baselines import PoissonGLMM
        >>> knobs = {"n_vehicle_models": 24, "vehicle_model_weight": 0.5}
        >>> task = make_task(0, n_policies=10_000, overrides=knobs)
        >>> train, test = task.split()
        >>> model = PoissonGLMM().fit(train)
        >>> X = test.X.copy()
        >>> X["vehicle_model"] = X["vehicle_model"].where(np.zeros(len(X), dtype=bool))
        >>> bool(X["vehicle_model"].isna().all())
        True
        >>> unknown = Dataset(test.policy_id, X, test.exposure, None)
        >>> ratio = model.predict(test) / model.predict(unknown)
        >>> effect = test.X["vehicle_model"].map(model.random_effects["vehicle_model"])
        >>> bool(np.allclose(ratio, np.exp(effect.astype(float))))
        True
        """
        name = type(self).__name__
        result = self._fitted()
        dataset = check_dataset(data, f"{name}.predict")
        X = dataset.X  # noqa: N806
        codes = [effect.column.codes(X, name, missing=True) for effect in result.effects]
        eta = result.design.linear_predictor(X, result.params)
        for effect, level in zip(result.random_effects, codes, strict=True):
            # One more effect, 0, for the code -1 of a missing level (rule 3 of spec §13.9).
            eta += np.append(effect, 0.0)[level]
        return rate_from_log(eta)

    def _fitted(self) -> _GlmmFit:
        if self._result is None:
            raise not_fitted(type(self).__name__)
        return self._result

    @property
    def _imputed(self) -> dict[str, float | str]:
        """The imputation value of every column the fixed part imputes (spec §13.9; private)."""
        return dict(self._fitted().design.rules.imputed)

    @property
    def _missing_columns(self) -> dict[str, tuple[str, ...]]:
        """The kept missing indicators with their merged columns (spec §13.9; private)."""
        return self._fitted().design.rules.missing_columns

    @property
    def columns(self) -> tuple[str, ...]:
        """Names of the columns of the fixed part, in the order of `params`.

        With missing training values, the indicators ``missing[<column>]`` that
        the defect rules keep come last (spec §13.9).
        """
        return self._fitted().design.columns

    @property
    def params(self) -> pd.Series:
        """Fitted coefficients of the fixed part on the log scale, indexed by design column.

        As for `PoissonGLM` without high-cardinality columns: the coefficient
        of a column that the training data cannot estimate (zero on every
        training policy, a non-negative column whose training policies have
        no claims, or a column that depends linearly on the others) is 0.
        """
        result = self._fitted()
        return pd.Series(result.params.copy(), index=pd.Index(result.design.columns, dtype=object))

    @property
    def random_effects(self) -> dict[str, pd.Series]:
        """The random effects on the log scale, by column.

        A dict with the keys ``"vehicle_model"`` and ``"postcode"`` of the
        columns present at fit, in that order (empty without them). Each value
        is a ``pandas.Series`` named after the column, with one effect per
        label of its category list, in category order. The effect of a level
        adds to the fixed effect of its brand or region.
        """
        result = self._fitted()
        return {
            effect.column.name: pd.Series(
                values.copy(),
                index=pd.Index(effect.column.labels, dtype=object),
                name=effect.column.name,
            )
            for effect, values in zip(result.effects, result.random_effects, strict=True)
        }

    @property
    def variance_components(self) -> dict[str, float]:
        """The estimated variance parameters of the random effects.

        The keys of the columns present at fit, in block order (empty without
        them):

        * ``"sigma_vehicle_model"``: the standard deviation ``lambda_m**-0.5``
          of a vehicle-model effect;
        * spatial: ``"tau_postcode"``, the precision scale ``lambda_s +
          lambda_n``, and ``"rho_postcode"``, the spatial weight ``lambda_s /
          (lambda_s + lambda_n)`` of the Leroux prior ``tau [rho L_G + (1 -
          rho) I]``;
        * otherwise ``"sigma_postcode"``: the standard deviation
          ``lambda_n**-0.5`` of a postcode effect.
        """
        result = self._fitted()
        out: dict[str, float] = {}
        slot = 0
        for effect in result.effects:
            name = effect.column.name
            if effect.grid is None:
                out[f"sigma_{name}"] = float(result.penalties[slot] ** -0.5)
            else:
                smooth, nugget = result.penalties[slot : slot + 2]
                out[f"tau_{name}"] = float(smooth + nugget)
                out[f"rho_{name}"] = float(smooth / (smooth + nugget))
            slot += effect.n_penalties
        return out

    @property
    def converged(self) -> bool:
        """Whether the penalty updates and the final Newton fit both converged.

        Without high-cardinality columns: whether the Newton fit converged.
        """
        return self._fitted().converged

    @property
    def n_outer(self) -> int:
        """Number of penalty updates (0 without high-cardinality columns)."""
        return self._fitted().n_outer

    @property
    def n_iter(self) -> int:
        """Number of Newton iterations over all fits at fixed penalties, the final one included."""
        return self._fitted().n_iter
