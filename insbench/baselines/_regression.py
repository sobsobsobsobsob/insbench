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

Data defects (spec §13.9, D-127, D-141): every regression learns the defect
rules of `insbench.baselines._defects` on its training rows and wraps its
v0.3 design in `DefectDesign`, which imputes the missing and invalid cells
and appends the kept missing indicators. On data without defects the rules
change nothing, so the results are those of v0.3, bit for bit.
"""

import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Self

import numpy as np
import numpy.typing as npt
import pandas as pd

from insbench.baselines._base import (
    FloatArray,
    check_column_names,
    check_dataset,
    check_training_data,
    not_fitted,
    optional_import,
    rate_from_log,
    training_arrays,
)
from insbench.baselines._defects import DefectRules, learn_rules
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


class DefectDesign(Design):
    """A v0.3 design on imputed features, followed by the kept missing indicators.

    The fixed design of a regression under the defect rules of spec §13.9:
    `matrix` and `linear_predictor` read the observed features, replace
    their missing and invalid cells by the imputation values of `rules`
    (`insbench.baselines._defects.DefectRules.impute`) before passing them to
    `base`, and append one 0/1 column per kept indicator
    (`insbench.baselines._defects.DefectRules.indicator_matrix`), after every
    column of `base`. On features without missing or invalid values and
    without indicators both methods return exactly what `base` returns.

    In the flat regressions this is the ``base`` of
    `insbench.baselines._highcard.FlatDesign`, so the indicators come before
    the hc blocks.

    Parameters
    ----------
    base : Design
        The v0.3 design, learned from the imputed training features.
    rules : insbench.baselines._defects.DefectRules
        The fitted rules.

    Raises
    ------
    ValueError
        If the name of an indicator is also a column of `base` (an extra
        numeric column of ``X`` named ``missing[<col>]``).
    """

    def __init__(self, base: Design, rules: DefectRules) -> None:
        self.base = base
        self.rules = rules
        clash = [name for name in rules.indicator_names if name in base.columns]
        if clash:
            raise ValueError(f"X has the columns {clash}, whose names are taken by the design")
        self.columns = (*base.columns, *rules.indicator_names)

    def matrix(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        features, _ = self.rules.impute(X)
        base = self.base.matrix(features)
        if not self.rules.indicators:
            return base
        return np.ascontiguousarray(
            np.concatenate([base, self.rules.indicator_matrix(X)], axis=1), dtype=np.float64
        )

    def linear_predictor(self, X: pd.DataFrame, params: FloatArray) -> FloatArray:  # noqa: N803
        width = len(self.base.columns)
        features, _ = self.rules.impute(X)
        out = self.base.linear_predictor(features, params[:width])
        if self.rules.indicators:
            indicators = self.rules.indicator_matrix(X)
            for position, coefficient in enumerate(params[width:]):
                out += coefficient * indicators[:, position]
        return out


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
            rank = int(glm.df_model) + 1
            try:
                result = glm.fit(maxiter=MAX_ITERATIONS, cov_type=COV_TYPE)
                robust = np.asarray(result.cov_params(), dtype=np.float64)
            except np.linalg.LinAlgError:
                # The robust covariance inverts the information matrix. When the design is
                # rank deficient that matrix is singular, and whether the inversion raises or
                # returns huge numbers depends on the linear-algebra library. The covariance
                # is NaN in both cases; the coefficients do not need it.
                if rank == k:
                    raise
                result = glm.fit(maxiter=MAX_ITERATIONS)
                robust = np.full((k, k), np.nan)
        estimate = np.asarray(result.params, dtype=np.float64)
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
    _rules: DefectRules | None

    def __init__(self) -> None:
        # Fail when the model is created, not after the data has been prepared.
        optional_import("statsmodels.genmod.generalized_linear_model", type(self).__name__)
        self._design = None
        self._result = None
        self._rules = None

    @abstractmethod
    def _learn_design(self, X: pd.DataFrame, imputed: Mapping[str, BoolArray]) -> Design:  # noqa: N803
        """Learn the v0.3 design from the imputed training features.

        `imputed` maps every column with an imputed cell to the mask of those
        cells (empty on data without defects); `PoissonGAM` places its knots
        on the other values.
        """

    def _prepared_design(
        self,
        X: pd.DataFrame,  # noqa: N803
        counts: FloatArray,
        exposure: npt.ArrayLike,
        *,
        rows: BoolArray | None = None,
        high_cardinality: bool = True,
    ) -> DefectDesign:
        """Learn the defect rules on the training rows, then the design (spec §13.9).

        Parameters
        ----------
        X : pandas.DataFrame
            The training features.
        counts : numpy.ndarray
            Their claim counts.
        exposure : array_like
            Their exposures (capped at 1 by the rules).
        rows : numpy.ndarray of bool, optional
            The rows the model fits (`GammaGLM`: its claiming rows).
        high_cardinality : bool, default True
            Whether the model reads ``vehicle_model`` and ``postcode``.
        """
        rules = learn_rules(
            X,
            counts,
            exposure,
            model=type(self).__name__,
            rows=rows,
            high_cardinality=high_cardinality,
        )
        features, imputed = rules.impute(X)
        return DefectDesign(self._learn_design(features, imputed), rules)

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
            If `data` is not a `Dataset`, or a column ``vehicle_model`` or
            ``postcode`` that the model uses is not a pandas ``Categorical``.
        ValueError
            If a feature the model uses is absent, a label is not in its
            category list, an extra numeric column has an infinite value, or
            a column ``vehicle_model`` or ``postcode`` that the model uses
            does not have exactly the categories seen at fit. Missing and
            out-of-range values are imputed (spec §13.9).

        Examples
        --------
        The prediction is a rate per year. Multiply it by the exposure to get
        the expected number of claims of a policy:

        >>> from insbench import make_task
        >>> from insbench.baselines import PoissonGLM
        >>> task = make_task(0, n_policies=20_000)
        >>> train, test = task.split()
        >>> frequency = PoissonGLM().fit(train).predict(test)
        >>> frequency.shape, bool((frequency > 0).all())
        ((4000,), True)
        >>> expected_claims = frequency * test.exposure
        >>> round(float(expected_claims.sum())), int(test.claim_count.sum())
        (235, 227)
        """
        name = type(self).__name__
        design, result = self._fitted()
        dataset = check_dataset(data, f"{name}.predict")
        return rate_from_log(design.linear_predictor(dataset.X, result.params))

    def _fitted(self) -> tuple[Design, RegressionFit]:
        if self._design is None or self._result is None:
            raise not_fitted(type(self).__name__)
        return self._design, self._result

    def _fitted_rules(self) -> DefectRules:
        if self._rules is None:
            raise not_fitted(type(self).__name__)
        return self._rules

    @property
    def _imputed(self) -> dict[str, float | str]:
        """The imputation value of every column the model imputes (spec §13.9; private)."""
        return dict(self._fitted_rules().imputed)

    @property
    def _missing_columns(self) -> dict[str, tuple[str, ...]]:
        """The kept missing indicators with their merged columns (spec §13.9; private)."""
        return self._fitted_rules().missing_columns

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
        fit is the iteratively reweighted least squares (IRLS) of
        statsmodels. With one, the design gains one block of indicators per
        such column, and a sparse Newton engine written with numpy and scipy
        fits the model (spec §12.10).

        Missing and invalid values and recorded exposures above 1 are handled
        by the defect rules of spec §13.9: imputation, missing indicators,
        the parent's effect for a missing ``vehicle_model`` or ``postcode``,
        and the exposure capped at 1. They never warn, and on data without
        defects they change nothing.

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
            coefficients (the maximum-likelihood estimate does not exist
            then), if a feature the model uses is absent or has no valid
            training value, if a label is not in its category list, if an
            extra numeric column has an infinite value, or if the categories
            of a column ``vehicle_model`` or ``postcode`` are not the labels
            of its table.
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

        Examples
        --------
        On data without defects, and when no column is set to 0, the fit is
        balanced: the expected claims of the training policies equal the
        observed ones, in total and for every level of ``vehicle_brand``,
        ``fuel`` and ``region``. Each line shows both numbers:

        >>> from insbench import make_task
        >>> from insbench.baselines import PoissonGLM
        >>> task = make_task(0, n_policies=20_000)
        >>> train, test = task.split()
        >>> expected = PoissonGLM().fit(train).predict(train) * train.exposure
        >>> for fuel in ("petrol", "diesel", "hybrid"):
        ...     rows = (train.X["fuel"] == fuel).to_numpy()
        ...     print(fuel, round(float(expected[rows].sum())), train.claim_count[rows].sum())
        petrol 432 432
        diesel 486 486
        hybrid 61 61
        """
        name = type(self).__name__
        dataset = check_training_data(data, f"{name}.fit")
        counts, exposure = training_arrays(dataset, name)  # the exposure capped at 1
        check_column_names(dataset.X, name)
        design = self._prepared_design(dataset.X, counts, exposure)
        if not any(column in dataset.X.columns for column in HIGH_CARDINALITY_FEATURES):
            result = fit_poisson(
                design.matrix(dataset.X), counts, exposure, model=name, columns=design.columns
            )
            self._design, self._result, self._rules = design, result, design.rules
            return self
        # Imported here: the sparse engine imports this module (MIN_RATE_RATIO), so a
        # module-level import would be circular.
        from insbench.baselines._highcard import fit_flat_poisson

        self._design, self._result = fit_flat_poisson(
            design, dataset.X, counts, exposure, model=name
        )
        self._rules = design.rules
        return self
