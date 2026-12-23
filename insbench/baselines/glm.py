"""Poisson GLM on the linear design of the truth."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from insbench.baselines._base import (
    FloatArray,
    extra_numeric_columns,
    numeric_values,
    require_columns,
)
from insbench.baselines._regression import BoolArray, Design, PoissonRegression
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
    Its design is exactly the linear design of the truth (spec §5.1, D-025): an
    intercept, the six numeric features after their fixed transforms
    (``log(bonus_malus / 100)``, ``log(density)``, the others as they are) and
    one-hot columns of ``vehicle_brand``, ``fuel`` and ``region`` without their
    first level. ``area`` is not used: it is a coarsening of ``density``, and
    the truth does not use it either. Every other numeric column of ``X`` (the
    noise features ``aux_*``) enters linearly, after the 39 columns of the
    linear design. Other columns are ignored, except the two below.

    **High-cardinality columns** (spec §12.10, D-089, D-099). If ``X`` has a
    column ``vehicle_model`` or ``postcode`` (a task has them when its
    ``n_vehicle_models`` or ``n_postcodes`` is positive, as at level 3), this
    is the *flat* GLM: after the columns above, the design gains one block of
    indicators per such column, ``vehicle_model`` first, named
    ``vehicle_model[<label>]`` and ``postcode[<label>]``: one per level except
    one reference level per brand or region, the parent the level is nested in.
    With the brand and region columns, the blocks then span every level. The
    reference of a parent is, among its levels with training claims, the one
    with the most training exposure (the smallest code on a tie); a parent
    without training claims takes its level with the most training exposure.
    The flat GLM is fitted by a sparse Newton engine (numpy and scipy) instead
    of statsmodels; a level without training claims is dropped as above, with a
    `RuntimeWarning`, and predicted at its parent's reference rate, like a
    level without training policies. The column must be a pandas
    ``Categorical`` with the category list of a task that has as many levels:
    the vehicle models ``B01-001``, ``B01-002``, ... brand by brand, or the
    ``postcode`` column of `insbench.postcode_table`. At predict it must have
    exactly the categories seen at fit. A missing value takes its parent's
    effect (its row of the block is zero).

    **Data defects** (spec §13.9, D-127). Missing and invalid values and
    recorded exposures above 1 are handled internally, by rules that act only
    on a cell or row with a defect, so on data without defects they change
    nothing. A numeric feature outside its logical range (such as a sentinel
    age of 99) is treated as missing. The ranges are ``driver_age`` 18 to 90,
    ``licence_years`` 0 to 72, ``bonus_malus`` 50 to 230, ``vehicle_age`` 0 to
    30, ``vehicle_power`` 4 to 15 and ``density`` 1 to 30,000. Every missing
    value of a numeric column is imputed with the lower median of its valid
    training values, and every missing ``vehicle_brand``, ``fuel`` or
    ``region`` with its training mode weighted by ``min(exposure, 1)``. For
    each column with missing training values the design gains, at its end
    (before the blocks of ``vehicle_model`` and ``postcode``), an indicator
    column ``missing[<column>]``, 1 where the value is missing; columns missing
    on the same training policies share one indicator, named after the first,
    and an indicator whose policies have no claim is left out. The offset is
    ``log(min(exposure, 1))``. A label outside its category list still raises
    ``ValueError``, and the rules never warn.

    At level 0 the truth is log-linear in this design, so the GLM is correctly
    specified and its coefficients estimate the true ones (spec §8.4).

    Standard errors are robust (sandwich estimator HC0): the counts are
    overdispersed relative to the Poisson distribution because of the
    unobserved heterogeneity, which makes model-based standard errors too
    small.

    The exposure is the offset ``log(exposure)`` when fitting (capped at 1,
    see above); `predict` returns annual frequencies and does not use the
    exposure.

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
    The flat GLM instead sets the coefficients of the dependent columns to 0
    and their rows and columns of `covariance` to NaN; its other
    coefficients keep their covariance.

    Predictions extrapolate linearly on the scale of the design, also beyond
    the range of the training data.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench import make_task
    >>> from insbench.baselines import PoissonGLM
    >>> task = make_task(0, n_policies=20_000)
    >>> train, test = task.split()
    >>> model = PoissonGLM().fit(train)
    >>> model.converged, model.n_iter < 20, len(model.columns)
    (True, True, 39)
    >>> round(task.evaluate(model.predict(test), on=test).score, 1)
    0.9

    The coefficients are on the log scale. At level 0 each one estimates a
    true coefficient, which the card of the task records:

    >>> estimate, error = model.params["bonus_malus"], model.std_errors["bonus_malus"]
    >>> true = task.card().linear_coefficients["bonus_malus"]
    >>> round(float(estimate), 2), round(float(error), 2), round(true, 2)
    (1.24, 0.15, 1.35)

    ``fuel[diesel]`` and ``fuel[hybrid]`` compare with petrol, the reference
    level. Their difference compares diesel with hybrid: the ratio of the two
    frequencies, and from the covariance the standard error of its logarithm:

    >>> diesel, hybrid = "fuel[diesel]", "fuel[hybrid]"
    >>> relativity = np.exp(model.params[diesel] - model.params[hybrid])
    >>> cov = model.covariance
    >>> variance = cov.loc[diesel, diesel] + cov.loc[hybrid, hybrid] - 2 * cov.loc[diesel, hybrid]
    >>> round(float(relativity), 2), round(float(np.sqrt(variance)), 2)
    (0.91, 0.14)

    With a ``vehicle_model`` column it is the flat GLM: one indicator per
    model except the reference of each brand (here the more popular of its
    two models, which has the most exposure):

    >>> task = make_task(0, n_policies=20_000, overrides={"n_vehicle_models": 24})
    >>> train, test = task.split()
    >>> flat = PoissonGLM().fit(train)
    >>> len(flat.columns), flat.columns[39:41]
    (51, ('vehicle_model[B01-002]', 'vehicle_model[B02-002]'))
    """

    def __repr__(self) -> str:
        return "PoissonGLM()"

    def _learn_design(self, X: pd.DataFrame, imputed: Mapping[str, BoolArray]) -> Design:  # noqa: N803
        return _LinearDesign(extra_numeric_columns(X))
