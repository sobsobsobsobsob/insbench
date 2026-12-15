"""Poisson GLM on the linear design of the truth."""

import numpy as np
import pandas as pd

from insbench.baselines._base import (
    FloatArray,
    extra_numeric_columns,
    numeric_values,
    require_columns,
)
from insbench.baselines._regression import Design, PoissonRegression
from insbench.portfolio import DESIGN_COLUMNS, linear_design, linear_predictor

__all__ = ["PoissonGLM"]


class _LinearDesign(Design):
    """The linear design of spec §5.1 followed by the extra numeric columns.

    Shared by `PoissonGLM` and `GammaGLM`; `model` names the model in messages.
    """

    def __init__(self, extra: tuple[str, ...], model: str = "PoissonGLM") -> None:
        clash = [name for name in extra if name in DESIGN_COLUMNS]
        if clash:
            raise ValueError(
                f"X has the columns {clash}, whose names are taken by the linear design"
            )
        self.extra = extra
        self.model = model
        self.columns = (*DESIGN_COLUMNS, *extra)

    def matrix(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        base, _ = linear_design(X)
        if not self.extra:
            return base
        require_columns(X, self.extra, self.model)
        matrix = np.empty((len(X), len(self.columns)), dtype=np.float64)
        matrix[:, : base.shape[1]] = base
        for offset, name in enumerate(self.extra, start=base.shape[1]):
            matrix[:, offset] = numeric_values(X, name, self.model)
        return matrix

    def linear_predictor(self, X: pd.DataFrame, params: FloatArray) -> FloatArray:  # noqa: N803
        require_columns(X, self.extra, self.model)
        width = len(DESIGN_COLUMNS)
        out = linear_predictor(X, params[:width])
        for coefficient, name in zip(params[width:], self.extra, strict=True):
            out += coefficient * numeric_values(X, name, self.model)
        return out


class PoissonGLM(PoissonRegression):
    """Poisson GLM with log link, fitted with statsmodels.

    The model is ``claim_count ~ Poisson(exposure * exp(design @ params))``.
    Its design is exactly the linear design of the truth (spec §5.1, D-025;
    `insbench.portfolio.linear_design`): an intercept, the six numeric features
    after their fixed transforms (``log(bonus_malus / 100)``, ``log(density)``,
    the others as they are) and one-hot columns of ``vehicle_brand``, ``fuel``
    and ``region`` without their first level. ``area`` is not used: it is a
    coarsening of ``density``, and the truth does not use it either. Every
    other numeric column of ``X`` (the noise features ``aux_*``) enters
    linearly, after the 39 columns of the linear design. Other columns are
    ignored.

    At level 0 the truth is log-linear in this design, so the GLM is correctly
    specified and its coefficients estimate the true ones (spec §8.4).

    Standard errors are robust (sandwich estimator HC0): the counts are
    overdispersed relative to the Poisson distribution because of the
    unobserved heterogeneity, which makes model-based standard errors too
    small.

    The exposure is the offset ``log(exposure)`` when fitting; `predict`
    returns annual frequencies and does not use the exposure.

    Needs the ``baselines`` extra (statsmodels).

    Raises
    ------
    ImportError
        If statsmodels is not installed.

    Notes
    -----
    If a level of a categorical feature has no policy in the training data, its
    coefficient is not identified: it is reported as 0 (the level is predicted
    like the reference level) and its entries of `covariance` are NaN. The
    same holds for a level whose training policies have no claims, and for
    any other non-negative column whose training policies have no claims:
    the maximum-likelihood estimate of its coefficient would be minus
    infinity. Such policies are left out of the fit, and `fit` warns with a
    `RuntimeWarning` that names the columns. A training set without claims,
    or with no more policies than estimable coefficients, is refused with a
    `ValueError`: the maximum-likelihood estimate does not exist then. If
    the estimate fails to exist in another direction (a reference level
    without claims), `fit` warns that it may not exist; the test is a fitted
    rate below ``1e-4`` times the overall rate of the training data. With a
    design that is rank deficient for another reason (a numeric column that
    repeats others), the coefficients are the minimum-norm solution, the
    fitted values are still well defined and the whole `covariance` is NaN.

    Predictions extrapolate linearly on the scale of the design, also beyond
    the range of the training data.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.baselines import PoissonGLM
    >>> from insbench.portfolio import sample_exposure, sample_features
    >>> from insbench.rng import sample_stream
    >>> from insbench.task import Dataset
    >>> n = 5000
    >>> X = sample_features(
    ...     lambda name: sample_stream(0, "features", name), n, dependence_strength=1.0
    ... )
    >>> exposure = sample_exposure(
    ...     lambda name: sample_stream(0, "exposure", name), n, full_year_share=0.25
    ... )
    >>> rate = 0.3 * (X["bonus_malus"].to_numpy() / 100.0) ** 2.0
    >>> counts = sample_stream(0, "claims").poisson(exposure * rate)
    >>> data = Dataset(np.arange(1, n + 1), X, exposure, counts)
    >>> model = PoissonGLM().fit(data)
    >>> model.converged, len(model.params)
    (True, 39)
    >>> estimate, error = model.params["bonus_malus"], model.std_errors["bonus_malus"]
    >>> bool(abs(estimate - 2.0) < 3 * error)
    True
    >>> prediction = model.predict(data)
    >>> prediction.shape, bool((prediction > 0).all())
    ((5000,), True)
    """

    def __repr__(self) -> str:
        return "PoissonGLM()"

    def _learn_design(self, X: pd.DataFrame) -> Design:  # noqa: N803
        return _LinearDesign(extra_numeric_columns(X))
