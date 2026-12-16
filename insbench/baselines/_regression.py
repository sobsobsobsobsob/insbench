"""Regressions on a design built from the features: the shared parts and the Poisson fit.

`PoissonGLM` and `PoissonGAM` differ only in their design (the columns they
build from the features). This module holds everything else: the fit with
statsmodels, the robust covariance, the handling of columns that the training
data cannot estimate, the detection of fits whose estimate does not exist, and
the public attributes of a fitted model. `Regression` (prediction and the
fitted attributes) is shared with `GammaGLM`, which has a fit of its own
(`insbench.baselines.gamma`).

When the features have a high-cardinality column (``vehicle_model`` or
``postcode``), the Poisson regressions add one-hot blocks of it to their
design and fit with the sparse engine instead of statsmodels (spec §12.10,
D-099; `insbench.baselines._highcard`). Without such a column the v0.2 path
runs unchanged.
"""

import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Self

import numpy as np
import numpy.typing as npt
import pandas as pd

from insbench.baselines._base import (
    FloatArray,
    check_column_names,
    check_dataset,
    not_fitted,
    optional_import,
    rate_from_log,
    training_arrays,
)
from insbench.portfolio import HIGH_CARDINALITY_FEATURES
from insbench.task import Dataset

# White's sandwich estimator, without a small-sample factor. statsmodels returns this
# estimator for a GLM whichever of "HC0".."HC3" is requested (its GLM results have no
# HC1-HC3 variants), so HC0 is the name that says what is computed.
COV_TYPE: Final = "HC0"
MAX_ITERATIONS: Final = 100

MIN_RATE_RATIO: Final = 1e-4
"""Fitted rate, relative to the overall rate, below which a fit is reported as degenerate.

No plausible policy is ten thousand times less risky than the average one: the
true frequencies of insbench worlds stay above 0.05 of the overall rate (0.06
to 0.16 measured in 30 worlds of levels 0 and 2), and so do those of motor
portfolios. Where the maximum-likelihood estimate does not exist (separation:
a set of policies without claims that some direction of the coefficients can
push towards a rate of 0), IRLS drives the fitted rates of those policies
towards 0 until it stops, and they end up far below this ratio (1e-5 to 1e-31
measured). A fitted rate below it is therefore reported: the estimate may not
exist, or is so extreme in some direction that the prediction is meaningless.
"""

BoolArray = npt.NDArray[np.bool_]


class Design(ABC):
    """The columns a regression builds from the features, learned from the training data."""

    columns: tuple[str, ...]
    """Names of the columns, in the order of the coefficients."""

    @abstractmethod
    def matrix(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        """Return the dense design matrix of `X`, shape ``(len(X), len(columns))``."""

    @abstractmethod
    def linear_predictor(self, X: pd.DataFrame, params: FloatArray) -> FloatArray:  # noqa: N803
        """Return ``matrix(X) @ params`` without forming the matrix."""


@dataclass(frozen=True)
class RegressionFit:
    """Result of `fit_poisson` and of `insbench.baselines.gamma.fit_gamma`."""

    params: FloatArray
    """Coefficients, shape ``(p,)``; 0 for a column the training data cannot estimate."""

    covariance: FloatArray
    """Robust covariance of `params`, shape ``(p, p)``; NaN where not identified."""

    converged: bool
    n_iter: int


PoissonFit = RegressionFit
"""The name of `RegressionFit` before the gamma regression shared it."""


def column_names(columns: Sequence[str] | None, mask: BoolArray) -> list[str]:
    """Return the names of the columns selected by `mask` (their positions without names)."""
    positions = np.flatnonzero(mask)
    if columns is None:
        return [f"column {int(index)}" for index in positions]
    return [columns[int(index)] for index in positions]


def fit_poisson(
    design: FloatArray,
    counts: FloatArray,
    exposure: FloatArray,
    *,
    model: str,
    columns: Sequence[str] | None = None,
) -> RegressionFit:
    """Fit ``counts ~ Poisson(exposure * exp(design @ params))`` by maximum likelihood.

    The fit is statsmodels' ``GLM`` (Poisson family, log link, offset
    ``log(exposure)``, IRLS). The covariance is the sandwich estimator ``HC0``
    (``B M B`` with ``B = (X' diag(mu) X)^-1`` and ``M = X' diag((N - mu)^2) X``,
    no small-sample factor), which stays valid when the counts are overdispersed relative to the
    Poisson distribution, as they are under unobserved heterogeneity.

    Before the fit, two kinds of columns are found that the training data
    cannot estimate. Both are left out of the fit; their coefficient is 0 and
    their row and column of the covariance are NaN.

    * A column that is zero for every training policy (the one-hot column of
      a level without policies) carries no information.
    * A column that is non-negative on the training data and whose support
      (the policies where it is non-zero) has no claims (a level with
      policies but without claims, or a B-spline basis function over a
      range without claims): the likelihood grows without bound as its
      coefficient falls to minus infinity, so the maximum-likelihood
      estimate does not exist. The policies of its support are left out of
      the fit as well, because in that limit their fitted means are 0 and
      they add nothing to the likelihood; the remaining coefficients are then
      the finite part of the limit. One `RuntimeWarning` names these columns.

    If, after that, the remaining policies are no more than the remaining
    columns, the fit is refused: the fitted means can then reproduce the
    counts, and as soon as one policy has no claims the estimate generally
    does not exist. If
    the remaining columns are linearly dependent (more policies than columns,
    but a rank-deficient design), statsmodels returns the minimum-norm
    solution; the fitted values are then still well defined, but the
    individual coefficients are not, and the whole covariance is NaN.

    Other directions in which the estimate does not exist (for example a
    reference level, or the range of the dropped first B-spline basis
    function, without claims) cannot be seen in single columns. They are
    detected after the fit: IRLS then drives the fitted means of the
    policies concerned towards 0 until it stops, so their fitted rates end
    up many orders of magnitude below the overall rate. A fitted rate below
    `MIN_RATE_RATIO` times the overall rate ``sum(counts) / sum(exposure)``
    of the fit, or statsmodels' ``PerfectSeparationWarning``, gives a
    `RuntimeWarning` that the estimate may not exist and that the
    predictions for those policies are unreliable. The same warning comes
    from fits so extreme in some direction that their rates fall that low,
    which happens with many columns for the number of claims.

    Parameters
    ----------
    design : numpy.ndarray
        float64 matrix of shape ``(n, p)``.
    counts : numpy.ndarray
        Claim counts as float64, shape ``(n,)``.
    exposure : numpy.ndarray
        Strictly positive exposures, shape ``(n,)``.
    model : str
        Name of the baseline, for messages.
    columns : sequence of str, optional
        Names of the ``p`` columns, for messages.

    Returns
    -------
    RegressionFit

    Raises
    ------
    ImportError
        If statsmodels is not installed.
    ValueError
        If there are no claims, or no more policies than estimable columns:
        the Poisson maximum-likelihood estimate does not exist then.
    RuntimeError
        If statsmodels fails or returns coefficients that are not finite.

    Warns
    -----
    RuntimeWarning
        If columns are left out because their policies have no claims, if
        the estimate may not exist in another direction, or if IRLS did not
        converge within 100 iterations.
    """
    glm_module = optional_import("statsmodels.genmod.generalized_linear_model", model)
    families = optional_import("statsmodels.genmod.families", model)
    exceptions = optional_import("statsmodels.tools.sm_exceptions", model)

    n, p = design.shape
    claimed = counts > 0.0
    if not bool(claimed.any()):
        raise ValueError(
            f"{model}.fit needs at least one claim: without claims the Poisson "
            "maximum-likelihood estimate does not exist"
        )
    nonzero = design != 0.0
    # Non-negative columns whose policies have no claims: their estimate is minus infinity.
    without_claims = (
        nonzero.any(axis=0) & (design >= 0.0).all(axis=0) & ~nonzero[claimed].any(axis=0)
    )
    dropped = bool(without_claims.any())
    if dropped:
        keep = ~nonzero[:, without_claims].any(axis=1)
        design, counts, exposure = design[keep], counts[keep], exposure[keep]
        nonzero = nonzero[keep]
    active = nonzero.any(axis=0)
    exog = design if bool(active.all()) else np.ascontiguousarray(design[:, active])
    n_fit, k = exog.shape
    if n_fit <= k:
        left_out = (
            f" (after leaving out the {n - n_fit:,} policies of design columns without claims)"
        )
        raise ValueError(
            f"{model}.fit needs more training policies than estimable coefficients, but it "
            f"has {n_fit:,} policies{left_out if dropped else ''} for {k} coefficients: the "
            "fitted means can then reproduce the counts, and the Poisson maximum-likelihood "
            "estimate generally does not exist"
        )
    if dropped:
        warnings.warn(
            f"{model}: the training policies of the columns "
            f"{column_names(columns, without_claims)} have no claims, so their coefficients "
            "have no maximum-likelihood estimate; they are set to 0 (their covariance is "
            f"NaN) and those {n - n_fit:,} policies are left out of the fit",
            RuntimeWarning,
            stacklevel=3,
        )
    try:
        glm = glm_module.GLM(counts, exog, family=families.Poisson(), offset=np.log(exposure))
        with warnings.catch_warnings(record=True) as caught:
            # Two statsmodels warnings are silenced, because this function reports their
            # conditions itself: non-convergence through the RuntimeWarning below and
            # `converged`; a rank-deficient design (SingularMatrixWarning, raised by
            # statsmodels 0.15 and later) through the NaN covariance. Every warning is
            # recorded: PerfectSeparationWarning becomes the RuntimeWarning below, the
            # others are raised again after the fit, under the caller's filters.
            warnings.simplefilter("always")
            warnings.simplefilter("ignore", exceptions.ConvergenceWarning)
            warnings.simplefilter("ignore", exceptions.SingularMatrixWarning)
            result = glm.fit(maxiter=MAX_ITERATIONS, cov_type=COV_TYPE)
        rank = int(glm.df_model) + 1
        estimate = np.asarray(result.params, dtype=np.float64)
        robust = np.asarray(result.cov_params(), dtype=np.float64)
        fitted_rate = np.asarray(result.mu, dtype=np.float64) / exposure
        converged = bool(result.converged)
        n_iter = int(result.fit_history["iteration"])
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
        raise RuntimeError(
            f"{model} could not be fitted: statsmodels failed with {error!r}"
        ) from error
    separation = False
    for record in caught:
        if issubclass(record.category, exceptions.PerfectSeparationWarning):
            separation = True
        else:
            warnings.warn_explicit(record.message, record.category, record.filename, record.lineno)
    if not np.isfinite(estimate).all():
        raise RuntimeError(
            f"{model} could not be fitted: the coefficients are not finite; the training "
            "data may be too small or degenerate for this model"
        )

    params = np.zeros(p, dtype=np.float64)
    params[active] = estimate
    covariance = np.full((p, p), np.nan, dtype=np.float64)
    if rank == k and bool(np.isfinite(robust).all()):
        covariance[np.ix_(active, active)] = robust
    overall = float(counts.sum() / exposure.sum())
    vanishing = int(np.count_nonzero(fitted_rate < MIN_RATE_RATIO * overall))
    if separation or vanishing:
        warnings.warn(
            f"{model}: the maximum-likelihood estimate may not exist; {vanishing:,} training "
            f"policies have fitted rates below {MIN_RATE_RATIO:g} times the overall rate, "
            "as when the policies of a level or range without claims are separated from the "
            "others. The coefficients, their standard errors and the predictions for such "
            "policies are unreliable",
            RuntimeWarning,
            stacklevel=3,
        )
    if not converged:
        warnings.warn(
            f"{model} did not converge in {n_iter} IRLS iterations; the coefficients are "
            "those of the last iteration",
            RuntimeWarning,
            stacklevel=3,
        )
    return RegressionFit(params=params, covariance=covariance, converged=converged, n_iter=n_iter)


class Regression(ABC):
    """Base class of the regressions: predict and the fitted attributes.

    A subclass learns its design from the training features (`_learn_design`)
    and implements `fit`, which sets ``_design`` and ``_result``. `predict`
    returns ``exp(design @ params)``: an annual frequency for the Poisson
    regressions, a mean claim amount for `GammaGLM`.
    """

    _design: Design | None
    _result: RegressionFit | None

    def __init__(self) -> None:
        # Fail when the model is created, not after the data has been prepared.
        optional_import("statsmodels.genmod.generalized_linear_model", type(self).__name__)
        self._design = None
        self._result = None

    @abstractmethod
    def _learn_design(self, X: pd.DataFrame) -> Design:  # noqa: N803
        """Learn the design from the training features."""

    @abstractmethod
    def fit(self, data: Dataset) -> Self:
        """Fit the model on a training dataset and return it."""

    def predict(self, data: Dataset) -> FloatArray:
        """Predict the annual claim frequency of every policy.

        Parameters
        ----------
        data : Dataset
            Policies to predict for. Only ``data.X`` is read: the prediction is
            a rate per unit of exposure and does not depend on the exposure or
            the claim counts of `data`.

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
            If `data` is not a `Dataset`.
        ValueError
            If a feature the model uses is missing or has missing, infinite or
            out-of-domain values.
        """
        name = type(self).__name__
        design, result = self._fitted()
        dataset = check_dataset(data, f"{name}.predict")
        return rate_from_log(design.linear_predictor(dataset.X, result.params))

    def _fitted(self) -> tuple[Design, RegressionFit]:
        if self._design is None or self._result is None:
            raise not_fitted(type(self).__name__)
        return self._design, self._result

    @property
    def columns(self) -> tuple[str, ...]:
        """Names of the design columns, in the order of the coefficients."""
        return self._fitted()[0].columns

    @property
    def params(self) -> pd.Series:
        """Fitted coefficients on the log scale, indexed by design column.

        The coefficient of a column that the training data cannot estimate is
        0. For the Poisson regressions, that is a column that is zero for
        every training policy (a categorical level without policies), or a
        non-negative column whose training policies have no claims (a level
        with policies but without claims); for `GammaGLM`, a column that is
        zero for every training policy with claims. A policy of such a level
        is predicted like one of the reference level; a level of
        ``vehicle_model`` or ``postcode`` like the reference level of its
        brand or region (spec §12.10).
        """
        design, result = self._fitted()
        return pd.Series(result.params.copy(), index=pd.Index(design.columns, dtype=object))

    @property
    def covariance(self) -> pd.DataFrame:
        """Robust (sandwich) covariance matrix of `params`.

        For the Poisson regressions it is White's HC0, which remains valid
        when the counts are overdispersed relative to the Poisson
        distribution; for `GammaGLM` the sandwich with one score per policy
        (clustered by policy). Rows and columns are labelled by design column.
        Entries are NaN where the training data do not identify a coefficient:
        the row and column of a column whose coefficient is set to 0 (see
        `params`), and the whole matrix when the design is rank deficient.
        With a ``vehicle_model`` or ``postcode`` column (the sparse engine)
        a rank-deficient design has NaN only in the rows and columns of the
        dependent columns, whose coefficients are 0.
        """
        design, result = self._fitted()
        index = pd.Index(design.columns, dtype=object)
        return pd.DataFrame(result.covariance.copy(), index=index, columns=index)

    @property
    def std_errors(self) -> pd.Series:
        """Robust standard errors of `params`: the square roots of the diagonal of `covariance`."""
        design, result = self._fitted()
        return pd.Series(
            np.sqrt(np.diag(result.covariance)), index=pd.Index(design.columns, dtype=object)
        )

    @property
    def converged(self) -> bool:
        """Whether IRLS converged (change of the deviance below 1e-8) within 100 iterations.

        For `GammaGLM` after an IRLS that failed or did not converge: whether
        the Newton fallback converged. For a Poisson regression with a
        ``vehicle_model`` or ``postcode`` column: whether the Newton
        iterations of the sparse engine converged.
        """
        return self._fitted()[1].converged

    @property
    def n_iter(self) -> int:
        """Number of IRLS iterations used (for a `GammaGLM` fallback: Newton steps taken).

        For a Poisson regression with a ``vehicle_model`` or ``postcode``
        column: the Newton iterations of the sparse engine.
        """
        return self._fitted()[1].n_iter


class PoissonRegression(Regression):
    """Base class of `PoissonGLM` and `PoissonGAM`: the Poisson fit."""

    def fit(self, data: Dataset) -> Self:
        """Fit the model by maximum likelihood.

        Without a column ``vehicle_model`` or ``postcode`` in ``data.X`` the
        fit is statsmodels' IRLS (`fit_poisson`), as in v0.2. With one, the
        design gains one one-hot block per such column and the fit is the
        sparse Newton engine (spec §12.10; `insbench.baselines._highcard`).

        Parameters
        ----------
        data : Dataset
            Training data. The exposure enters as the offset ``log(exposure)``.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`, or a column ``vehicle_model`` or
            ``postcode`` is not a pandas ``Categorical``.
        ValueError
            If the dataset is empty or has no claims, if it has no more
            policies than estimable coefficients (the maximum-likelihood
            estimate does not exist then), if a feature the model uses is
            missing or has missing, infinite or out-of-domain values, or if
            the categories of a column ``vehicle_model`` or ``postcode`` are
            not the labels of its table.
        RuntimeError
            If the fit fails numerically.

        Warns
        -----
        RuntimeWarning
            If design columns are set to 0 because their training policies
            have no claims (the warning names them; the sparse path names
            the first 10 and counts the others), if the maximum-likelihood
            estimate may not exist for another reason (a reference level or
            a spline range without claims), or if the fit did not converge
            (see `converged`).
        """
        name = type(self).__name__
        dataset = check_dataset(data, f"{name}.fit")
        counts, exposure = training_arrays(dataset, name)
        check_column_names(dataset.X, name)
        design = self._learn_design(dataset.X)
        if not any(column in dataset.X.columns for column in HIGH_CARDINALITY_FEATURES):
            result = fit_poisson(
                design.matrix(dataset.X), counts, exposure, model=name, columns=design.columns
            )
            self._design, self._result = design, result
            return self
        # Imported here: the sparse engine imports this module (MIN_RATE_RATIO), so a
        # module-level import would be circular.
        from insbench.baselines._highcard import fit_flat_poisson

        self._design, self._result = fit_flat_poisson(
            design, dataset.X, counts, exposure, model=name
        )
        return self
