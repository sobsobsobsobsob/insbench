"""Poisson regression with a log link and an exposure offset, shared by the GLM and the GAM.

`PoissonGLM` and `PoissonGAM` differ only in their design (the columns they
build from the features). This module holds everything else: the fit with
statsmodels, the robust covariance, the handling of columns that the training
data cannot identify, and the public attributes of a fitted model.
"""

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Final, Self

import numpy as np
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
from insbench.task import Dataset

# White's sandwich estimator, without a small-sample factor. statsmodels returns this
# estimator for a GLM whichever of "HC0".."HC3" is requested (its GLM results have no
# HC1-HC3 variants), so HC0 is the name that says what is computed.
COV_TYPE: Final = "HC0"
MAX_ITERATIONS: Final = 100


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
class PoissonFit:
    """Result of `fit_poisson`."""

    params: FloatArray
    """Coefficients, shape ``(p,)``; 0 for a column that is zero on the training data."""

    covariance: FloatArray
    """Robust covariance of `params`, shape ``(p, p)``; NaN where not identified."""

    converged: bool
    n_iter: int


def fit_poisson(
    design: FloatArray, counts: FloatArray, exposure: FloatArray, *, model: str
) -> PoissonFit:
    """Fit ``counts ~ Poisson(exposure * exp(design @ params))`` by maximum likelihood.

    The fit is statsmodels' ``GLM`` (Poisson family, log link, offset
    ``log(exposure)``, IRLS). The covariance is the sandwich estimator ``HC0``
    (``B M B`` with ``B = (X' diag(mu) X)^-1`` and ``M = X' diag((N - mu)^2) X``,
    no small-sample factor), which stays valid when the counts are overdispersed relative to the
    Poisson distribution, as they are under unobserved heterogeneity.

    Columns that are zero for every training policy (the one-hot column of a
    level without policies) carry no information: they are left out of the
    fit, their coefficient is 0 and their covariance is NaN. If the remaining
    columns are still linearly dependent, or there are not more policies than
    columns, statsmodels returns the minimum-norm solution; the fitted values
    are then still well defined, but the individual coefficients are not, and
    the whole covariance is NaN.

    Parameters
    ----------
    design : numpy.ndarray
        float64 matrix of shape ``(n, p)``.
    counts : numpy.ndarray
        Claim counts as float64, shape ``(n,)``, not all zero.
    exposure : numpy.ndarray
        Strictly positive exposures, shape ``(n,)``.
    model : str
        Name of the baseline, for messages.

    Returns
    -------
    PoissonFit

    Raises
    ------
    ImportError
        If statsmodels is not installed.
    RuntimeError
        If statsmodels fails or returns coefficients that are not finite.

    Warns
    -----
    RuntimeWarning
        If IRLS did not converge within 100 iterations.
    """
    glm_module = optional_import("statsmodels.genmod.generalized_linear_model", model)
    families = optional_import("statsmodels.genmod.families", model)
    exceptions = optional_import("statsmodels.tools.sm_exceptions", model)

    n, p = design.shape
    active = (design != 0.0).any(axis=0)
    exog = design if bool(active.all()) else np.ascontiguousarray(design[:, active])
    k = exog.shape[1]
    # Without more policies than columns the fit can reproduce the counts, and a
    # sandwich of zero residuals says nothing: no covariance is reported then.
    cov_type = COV_TYPE if n > k else "nonrobust"
    try:
        glm = glm_module.GLM(counts, exog, family=families.Poisson(), offset=np.log(exposure))
        with warnings.catch_warnings():
            # Exactly three statsmodels warnings are silenced, because this function
            # reports their conditions itself: non-convergence through the RuntimeWarning
            # below and `converged`; a rank-deficient design (SingularMatrixWarning,
            # raised by statsmodels 0.15 and later) through the NaN covariance; fitted
            # means that reproduce the counts (PerfectSeparationWarning) are the
            # maximum-likelihood answer for a cell without claims, not a defect.
            warnings.simplefilter("ignore", exceptions.ConvergenceWarning)
            warnings.simplefilter("ignore", exceptions.PerfectSeparationWarning)
            warnings.simplefilter("ignore", exceptions.SingularMatrixWarning)
            result = glm.fit(maxiter=MAX_ITERATIONS, cov_type=cov_type)
        rank = int(glm.df_model) + 1
        estimate = np.asarray(result.params, dtype=np.float64)
        robust = np.asarray(result.cov_params(), dtype=np.float64)
        converged = bool(result.converged)
        n_iter = int(result.fit_history["iteration"])
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
        raise RuntimeError(
            f"{model} could not be fitted: statsmodels failed with {error!r}"
        ) from error
    if not np.isfinite(estimate).all():
        raise RuntimeError(
            f"{model} could not be fitted: the coefficients are not finite; the training "
            "data may be too small or degenerate for this model"
        )

    params = np.zeros(p, dtype=np.float64)
    params[active] = estimate
    covariance = np.full((p, p), np.nan, dtype=np.float64)
    if n > k and rank == k and bool(np.isfinite(robust).all()):
        covariance[np.ix_(active, active)] = robust
    if not converged:
        warnings.warn(
            f"{model} did not converge in {n_iter} IRLS iterations; the coefficients are "
            "those of the last iteration",
            RuntimeWarning,
            stacklevel=3,
        )
    return PoissonFit(params=params, covariance=covariance, converged=converged, n_iter=n_iter)


class PoissonRegression(ABC):
    """Base class of `PoissonGLM` and `PoissonGAM`: fit, predict and the fitted attributes."""

    _design: Design | None
    _result: PoissonFit | None

    def __init__(self) -> None:
        # Fail when the model is created, not after the data has been prepared.
        optional_import("statsmodels.genmod.generalized_linear_model", type(self).__name__)
        self._design = None
        self._result = None

    @abstractmethod
    def _learn_design(self, X: pd.DataFrame) -> Design:  # noqa: N803
        """Learn the design from the training features."""

    def fit(self, data: Dataset) -> Self:
        """Fit the model by maximum likelihood.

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
            If `data` is not a `Dataset`.
        ValueError
            If the dataset is empty or has no claims, or a feature the model
            uses is missing or has missing, infinite or out-of-domain values.
        RuntimeError
            If the fit fails numerically.

        Warns
        -----
        RuntimeWarning
            If the fit did not converge; see `converged`.
        """
        name = type(self).__name__
        dataset = check_dataset(data, f"{name}.fit")
        counts, exposure = training_arrays(dataset, name)
        check_column_names(dataset.X, name)
        design = self._learn_design(dataset.X)
        result = fit_poisson(design.matrix(dataset.X), counts, exposure, model=name)
        self._design, self._result = design, result
        return self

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

    def _fitted(self) -> tuple[Design, PoissonFit]:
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

        The coefficient of a column that is zero for every training policy (a
        categorical level without policies) is 0: such a policy is predicted
        like one of the reference level.
        """
        design, result = self._fitted()
        return pd.Series(result.params.copy(), index=pd.Index(design.columns, dtype=object))

    @property
    def covariance(self) -> pd.DataFrame:
        """Robust (sandwich, HC0) covariance matrix of `params`.

        It remains valid when the counts are overdispersed relative to the
        Poisson distribution. Rows and columns are labelled by design column.
        Entries are NaN where the training data do not identify a coefficient:
        the row and column of a design column that is zero for every training
        policy, and the whole matrix when the design is rank deficient or has
        no more policies than columns.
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
        """Whether IRLS converged (change of the deviance below 1e-8) within 100 iterations."""
        return self._fitted()[1].converged

    @property
    def n_iter(self) -> int:
        """Number of IRLS iterations used."""
        return self._fitted()[1].n_iter
