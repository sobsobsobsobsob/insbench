r"""Gamma GLM of the mean claim amount on the linear design of the truth (spec §10.8).

The claims of policy :math:`i` are :math:`Y_{i1}, \dots, Y_{iN_i}`, with total
:math:`S_i`. The model is :math:`\mathbb E[Y_{ij} \mid x_i] = \exp(x_i^\top
\theta)`, fitted by maximising the gamma likelihood of the individual claims.
Its score equation

.. math::

    \sum_i \sum_{j \le N_i} \frac{Y_{ij} - \mu_i}{\mu_i}\, x_i
    = \sum_i N_i\, \frac{S_i / N_i - \mu_i}{\mu_i}\, x_i = 0

depends on the claims of a policy only through :math:`S_i` and :math:`N_i`,
so the fit uses one row per claiming policy, with response :math:`S_i / N_i`
and weight :math:`N_i`. The covariance is the sandwich with one score per
policy, which stays valid when the claims of a policy are dependent (they
share the frailty :math:`\Theta_i` when ``freq_sev_dependence`` is not 0).

The fit is statsmodels' IRLS (Fisher scoring). With heavy-tailed amounts or a
wide spread of the severity, Fisher scoring for the gamma family with log
link can oscillate or diverge, because it has no step control and its
weights ignore how far each mean amount is from its fitted value; the fit
then falls back to Newton's method with step halving (`newton_gamma`), which
converges to the same maximum whenever it exists.
"""

import warnings
from collections.abc import Mapping, Sequence
from typing import Final, Self

import numpy as np
import pandas as pd
from scipy import linalg

from insbench.baselines._base import (
    FloatArray,
    check_column_names,
    check_training_data,
    claim_totals,
    extra_numeric_columns,
    optional_import,
    quiet_matmul,
)
from insbench.baselines._regression import (
    MAX_ITERATIONS,
    BoolArray,
    Design,
    Regression,
    RegressionFit,
    column_names,
)
from insbench.baselines.glm import _LinearDesign
from insbench.task import Dataset, claim_counts

__all__ = [
    "NEWTON_DECREMENT",
    "ROUNDING_DECREMENT",
    "GammaGLM",
    "clustered_covariance",
    "fit_gamma",
    "newton_gamma",
]

NEWTON_DECREMENT: Final = 1e-10
"""Newton decrement below which `newton_gamma` takes its last step and stops.

The decrement ``g' H^-1 g`` (gradient ``g`` and observed information ``H`` of
the gamma log-likelihood at scale 1) is twice the gain the next Newton step
promises. Below 1e-10 the coefficients are within about 1e-5 standard errors
of the maximum at unit dispersion, and the last step, taken in full, brings
them to rounding level (Newton converges quadratically there).

With weights so large that the deviance exceeds 1e10 (far beyond claim
counts), the decrement at the maximum is set by rounding, about ``eps**2``
times the deviance, and can stay above 1e-10; the iteration then stops below
`ROUNDING_DECREMENT` times the deviance instead.
"""

ROUNDING_DECREMENT: Final = 1e-20
"""Newton decrement, relative to the deviance, at which `newton_gamma` also stops.

Rounding leaves a decrement of about ``eps**2 = 5e-32`` times the deviance at
the maximum (the gradient is a sum of terms of the size of the deviance, with
relative error ``eps``); 1e-20 leaves a margin of 1e11 for the conditioning
of the design. It only matters when the deviance exceeds 1e10.
"""

_MAX_LOG_RATIO: Final = 700.0
"""Bound on ``log(mean amount / fitted mean)`` in `newton_gamma`, against overflow."""


def clustered_covariance(
    design: FloatArray, counts: FloatArray, mean_amount: FloatArray, fitted: FloatArray
) -> FloatArray:
    r"""Return the sandwich covariance of a gamma GLM with log link, one score per policy.

    With :math:`X` the design of the claiming policies (one row each),
    :math:`N` their claim counts, :math:`\bar Y = S / N` their mean amounts
    and :math:`\hat\mu` the fitted means,

    .. math::

        \hat\Sigma = B M B, \qquad
        B = (X^\top \operatorname{diag}(N)\, X)^{-1}, \qquad
        M = \sum_i u_i u_i^\top, \quad
        u_i = N_i\, \frac{\bar Y_i - \hat\mu_i}{\hat\mu_i}\, x_i
            = \sum_{j \le N_i} \frac{Y_{ij} - \hat\mu_i}{\hat\mu_i}\, x_i .

    :math:`B` is the inverse expected information of the claims (for the
    gamma family with log link every claim has the IRLS weight 1, whatever
    the dispersion, which cancels from :math:`B M B`) and :math:`u_i` the
    score of policy :math:`i`, the sum of the scores of its claims. No
    small-sample factor is applied. Summing the scores within a policy before
    squaring makes this the cluster-robust covariance with the policies as
    clusters: it does not assume that the claims of a policy are independent.

    Parameters
    ----------
    design : numpy.ndarray
        Design of the claiming policies, shape ``(n, k)``, full column rank.
    counts : numpy.ndarray
        Their claim counts as float64, all positive, shape ``(n,)``.
    mean_amount : numpy.ndarray
        Their mean claim amounts ``S / N``, shape ``(n,)``.
    fitted : numpy.ndarray
        The fitted mean amounts, strictly positive, shape ``(n,)``.

    Returns
    -------
    numpy.ndarray
        Symmetric matrix of shape ``(k, k)``.

    Examples
    --------
    One coefficient (an intercept) fitted to two policies: the estimate is the
    mean amount per claim, and the covariance is the sum of the squared policy
    scores over the squared number of claims.

    >>> import numpy as np
    >>> from insbench.baselines.gamma import clustered_covariance
    >>> counts = np.array([1.0, 3.0])
    >>> mean_amount = np.array([1.0, 3.0])  # totals 1 and 9: 10 over 4 claims
    >>> fitted = np.full(2, 2.5)
    >>> clustered_covariance(np.ones((2, 1)), counts, mean_amount, fitted)
    array([[0.045]])
    >>> scores = counts * (mean_amount - fitted) / fitted
    >>> float(np.sum(scores**2) / counts.sum() ** 2)
    0.045
    """
    # sqrt(N) X = Q R gives X' diag(N) X = R'R, so B U' = R^-1 R^-T U' with U the scores.
    upper = np.linalg.qr(np.sqrt(counts)[:, None] * design, mode="r")
    scores = design * (counts * (mean_amount - fitted) / fitted)[:, None]
    half = linalg.solve_triangular(upper, scores.T, trans="T")
    influence = linalg.solve_triangular(upper, half)
    return quiet_matmul(influence, influence.T)  # D-194


def _gamma_deviance(log_ratio: FloatArray, counts: FloatArray) -> float:
    """Return ``2 sum(N (r - log(r) - 1))`` with ``log(r)`` given, ``r`` the mean over the fit."""
    bounded = np.clip(log_ratio, -_MAX_LOG_RATIO, _MAX_LOG_RATIO)
    with np.errstate(over="ignore"):
        return float(2.0 * np.sum(counts * (np.expm1(bounded) - bounded)))


def newton_gamma(
    design: FloatArray,
    counts: FloatArray,
    mean_amount: FloatArray,
    *,
    maxiter: int,
    start: FloatArray | None = None,
) -> tuple[FloatArray, bool, int]:
    r"""Maximise the gamma likelihood with log link by Newton's method with step halving.

    The rows are policies with claims: mean amount :math:`\bar Y_i`, weight
    :math:`N_i`. The gamma log-likelihood at unit dispersion,
    :math:`-\sum_i N_i (\bar Y_i / \mu_i + \log \mu_i)` with
    :math:`\log \mu_i = x_i^\top \theta`, is strictly concave in the linear
    predictor: its observed information :math:`X^\top \operatorname{diag}(N
    \bar Y / \mu) X` is positive definite for a design of full rank. Each
    Newton step is a weighted least-squares fit (weights :math:`N_i \bar Y_i /
    \mu_i`, working response :math:`1 - \mu_i / \bar Y_i`), halved until the
    gamma deviance falls by at least a small fraction of the predicted
    decrease (Armijo's rule). So the deviance falls at every step and the
    iteration converges to the maximum from any start; near it, the
    convergence is quadratic.

    The default start is the weighted least-squares fit of :math:`\log \bar Y`
    on the design; from there full steps are almost always accepted, because
    the weights :math:`N_i \bar Y_i / \mu_i` damp the policies whose fitted
    means are too large. The iteration stops, after taking that last step,
    when the Newton decrement is below `NEWTON_DECREMENT` or below
    `ROUNDING_DECREMENT` times the deviance (which matters only with weights
    far larger than claim counts); it gives up, not converged, when no step
    of at least ``2**-40`` decreases the deviance.

    Parameters
    ----------
    design : numpy.ndarray
        Design of the policies with claims, shape ``(n, k)``. If it is rank
        deficient, the steps are minimum-norm solutions.
    counts : numpy.ndarray
        Their claim counts, shape ``(n,)``: positive weights, at least 1 for
        `NEWTON_DECREMENT` to mean what it says (with much smaller weights
        the decrement shrinks with them, and the iteration stops early).
    mean_amount : numpy.ndarray
        Their mean claim amounts, positive, shape ``(n,)``.
    maxiter : int
        Largest number of Newton steps.
    start : numpy.ndarray, optional
        Starting coefficients, shape ``(k,)``, instead of the least-squares
        fit of the log mean amounts.

    Returns
    -------
    params : numpy.ndarray
        The coefficients, shape ``(k,)``.
    converged : bool
        Whether the decrement fell below its bound.
    n_iter : int
        Number of Newton steps taken. A step that no halving makes
        acceptable is not taken and not counted, so when the iteration gives
        up, ``n_iter`` is below `maxiter`.

    Examples
    --------
    An intercept and one binary column: the maximum reproduces the mean
    amount per claim of each group, 200 and 400.

    >>> import numpy as np
    >>> from insbench.baselines.gamma import newton_gamma
    >>> design = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    >>> counts = np.array([1.0, 2.0, 1.0, 1.0])
    >>> mean_amount = np.array([100.0, 250.0, 300.0, 500.0])
    >>> params, converged, n_iter = newton_gamma(design, counts, mean_amount, maxiter=100)
    >>> np.exp(params.cumsum()).round(9), converged
    (array([200., 400.]), True)
    """
    log_mean = np.log(mean_amount)
    root_counts = np.sqrt(counts)
    if start is None:
        params = np.linalg.lstsq(design * root_counts[:, None], log_mean * root_counts, rcond=None)[
            0
        ]
    else:
        params = np.array(start, dtype=np.float64)
    log_ratio = log_mean - quiet_matmul(design, params)  # D-194
    deviance = _gamma_deviance(log_ratio, counts)
    converged = False
    iteration = 0
    while iteration < maxiter:
        iteration += 1
        bounded = np.clip(log_ratio, -_MAX_LOG_RATIO, _MAX_LOG_RATIO)
        with np.errstate(over="ignore"):
            root_weight = np.sqrt(counts * np.exp(bounded))
            gradient = quiet_matmul(design.T, counts * np.expm1(bounded))  # D-194
        working = -np.expm1(-bounded)
        step = np.linalg.lstsq(design * root_weight[:, None], working * root_weight, rcond=None)[0]
        decrement = float(step @ gradient)
        if decrement <= max(NEWTON_DECREMENT, ROUNDING_DECREMENT * deviance):
            params = params + step
            converged = True
            break
        shift = quiet_matmul(design, step)  # D-194
        size = 1.0
        while size >= 2.0**-40:
            trial = _gamma_deviance(log_ratio - size * shift, counts)
            # Armijo: the deviance (-2 log-likelihood) falls by 1e-4 of the predicted decrease.
            if trial <= deviance - 2e-4 * size * decrement:
                break
            size *= 0.5
        else:
            iteration -= 1  # no step decreases the deviance: not taken, not converged
            break
        params = params + size * step
        log_ratio = log_ratio - size * shift
        deviance = trial
    return params, converged, iteration


def fit_gamma(
    design: FloatArray,
    counts: FloatArray,
    totals: FloatArray,
    *,
    model: str,
    columns: Sequence[str] | None = None,
) -> RegressionFit:
    r"""Fit ``E[amount] = exp(design @ params)`` to the claims by gamma maximum likelihood.

    The fit is statsmodels' ``GLM`` (gamma family, log link, IRLS) on one row
    per policy with claims: response ``totals / counts`` (the mean amount of
    its claims) and ``var_weights = counts``. This gives the estimates of the
    fit on one row per claim, because the gamma score of the claims of a
    policy depends on them only through their total. If IRLS fails or does
    not converge within 100 iterations (Fisher scoring has no step control
    and can oscillate or diverge with heavy-tailed amounts), the estimate is
    computed by `newton_gamma` instead, which converges to the same maximum;
    ``converged`` and ``n_iter`` then describe the Newton iteration. The
    covariance is `clustered_covariance`, the sandwich with one score per
    policy.

    Columns that are zero for every policy with claims carry no information
    on the amounts: they are left out of the fit, their coefficient is 0 and
    their row and column of the covariance are NaN. If such a column is not
    zero for every policy (a categorical level whose training policies have
    no claims), one `RuntimeWarning` names it.

    With positive amounts the gamma log-likelihood is strictly concave in the
    linear predictor and tends to minus infinity as any fitted mean tends to
    0 or infinity, so its maximum exists and is unique whenever the design of
    the claiming policies has full column rank: unlike the Poisson fit, there
    is no separation. If the policies with claims are no more than the
    estimable columns, the fitted means reproduce every mean amount and the
    covariance cannot be estimated, so the fit is refused. If the design is
    rank deficient for another reason, statsmodels returns the minimum-norm
    solution and the whole covariance is NaN.

    Parameters
    ----------
    design : numpy.ndarray
        float64 matrix of shape ``(n, p)``, one row per training policy (with
        or without claims).
    counts : numpy.ndarray
        Claim counts as float64, shape ``(n,)``.
    totals : numpy.ndarray
        Total claim amount of every policy, shape ``(n,)``: positive where
        the count is positive (0 elsewhere; not read there).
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
        If there are no claims, or no more policies with claims than
        estimable columns.
    RuntimeError
        If statsmodels fails or returns coefficients that are not finite.

    Warns
    -----
    RuntimeWarning
        If columns are left out because their training policies have no
        claims, or if neither IRLS nor the Newton fallback converged: the
        message says whether Newton used its 100 steps or stopped earlier
        because no step decreased the deviance.

    Examples
    --------
    An intercept and one binary column: the estimates reproduce the mean
    amount per claim of each group.

    >>> import numpy as np
    >>> from insbench.baselines.gamma import fit_gamma
    >>> design = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    >>> counts = np.array([1.0, 2.0, 1.0, 0.0, 1.0])
    >>> totals = np.array([100.0, 500.0, 300.0, 0.0, 500.0])
    >>> fit = fit_gamma(design, counts, totals, model="GammaGLM")
    >>> np.exp(fit.params.cumsum()).round(6)  # 600 / 3 and 800 / 2
    array([200., 400.])
    """
    glm_module = optional_import("statsmodels.genmod.generalized_linear_model", model)
    families = optional_import("statsmodels.genmod.families", model)
    exceptions = optional_import("statsmodels.tools.sm_exceptions", model)

    p = design.shape[1]
    claimed = counts > 0.0
    if not bool(claimed.any()):
        raise ValueError(
            f"{model}.fit needs at least one claim: a severity model is fitted on claim amounts"
        )
    nonzero = design != 0.0
    informative = nonzero[claimed].any(axis=0)
    without_claims = nonzero.any(axis=0) & ~informative
    exog = np.ascontiguousarray(design[np.ix_(claimed, informative)])
    weight = np.ascontiguousarray(counts[claimed])
    mean_amount = totals[claimed] / weight
    n_fit, k = exog.shape
    if n_fit <= k:
        raise ValueError(
            f"{model}.fit needs more training policies with claims than estimable "
            f"coefficients, but it has {n_fit:,} policies with claims for {k} coefficients: the "
            "fitted means can then reproduce the mean amount of every policy, and the "
            "covariance of the estimates cannot be estimated"
        )
    if bool(without_claims.any()):
        warnings.warn(
            f"{model}: the training policies of the columns "
            f"{column_names(columns, without_claims)} have no claims, so the claim amounts "
            "carry no information on their coefficients; they are set to 0 (their covariance "
            "is NaN)",
            RuntimeWarning,
            stacklevel=3,
        )
    try:
        family = families.Gamma(link=families.links.Log())
        glm = glm_module.GLM(mean_amount, exog, family=family, var_weights=weight)
        rank = int(glm.df_model) + 1
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
        raise RuntimeError(
            f"{model} could not be fitted: statsmodels failed with {error!r}"
        ) from error
    estimate: FloatArray | None = None
    converged, n_iter = False, 0
    with warnings.catch_warnings(record=True) as caught:
        # As in fit_poisson: non-convergence is reported below and by `converged`, a
        # rank-deficient design by the NaN covariance; other warnings are raised again.
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", exceptions.ConvergenceWarning)
        warnings.simplefilter("ignore", exceptions.SingularMatrixWarning)
        try:
            result = glm.fit(maxiter=MAX_ITERATIONS)
            estimate = np.asarray(result.params, dtype=np.float64)
            converged = bool(result.converged)
            n_iter = int(result.fit_history["iteration"])
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            pass  # IRLS diverged (an overflow of the fitted means): Newton below
    if estimate is not None and converged and bool(np.isfinite(estimate).all()):
        for record in caught:
            warnings.warn_explicit(record.message, record.category, record.filename, record.lineno)
    else:
        # The warnings of the abandoned IRLS (overflows, mostly) are dropped with it.
        estimate, converged, n_iter = newton_gamma(
            exog, weight, mean_amount, maxiter=MAX_ITERATIONS
        )
    # A non-finite product or mean raises the RuntimeError below, so no flag of the product
    # and the exponential carries information here; D-194: the Accelerate builds of numpy 2.1
    # and 2.2 set the three flags of matmul on finite input.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        fitted = np.exp(exog @ estimate)
    if not (np.isfinite(estimate).all() and np.isfinite(fitted).all() and (fitted > 0.0).all()):
        raise RuntimeError(
            f"{model} could not be fitted: the coefficients are not finite; the training "
            "data may be too small or degenerate for this model"
        )

    params = np.zeros(p, dtype=np.float64)
    params[informative] = estimate
    covariance = np.full((p, p), np.nan, dtype=np.float64)
    if rank == k:
        robust = clustered_covariance(exog, weight, mean_amount, fitted)
        if bool(np.isfinite(robust).all()):
            covariance[np.ix_(informative, informative)] = robust
    if not converged:
        # Not converged means that Newton ran, and n_iter counts its steps. It stops before
        # MAX_ITERATIONS only when no step decreases the deviance, and then more iterations
        # would not help. With 0 steps the estimates are its least-squares start.
        if n_iter < MAX_ITERATIONS:
            stop = f"stopped after {n_iter} steps because no step decreased the deviance"
        else:
            stop = f"did not converge in {n_iter} steps"
        last = "its least-squares start" if n_iter == 0 else "those of its last step"
        warnings.warn(
            f"{model} did not converge: IRLS failed or did not converge, and Newton with step "
            f"halving {stop}; the estimates are {last}",
            RuntimeWarning,
            stacklevel=3,
        )
    return RegressionFit(params=params, covariance=covariance, converged=converged, n_iter=n_iter)


class GammaGLM(Regression):
    r"""Gamma GLM with log link for the mean claim amount, fitted with statsmodels.

    The model is ``E[amount] = exp(design @ params)`` for every claim of a
    policy, with the design of `PoissonGLM` (spec §10.8): the linear design of
    the truth (an intercept, the six numeric features after their fixed
    transforms and one-hot columns of ``vehicle_brand``, ``fuel`` and
    ``region`` without their first level; 39 columns), then every other
    numeric column of ``X`` (the noise features ``aux_*``) linearly. ``area``
    and other non-numeric columns are not used.

    At level 0 the true severity is log-linear in this design and the body
    of the claim sizes is a gamma distribution, so the GLM is correctly
    specified and its coefficients estimate
    ``task.card().severity_linear_coefficients`` (`coefficient_recovery` with
    ``target="severity"``). The estimates stay consistent for any family and
    tail of the claim sizes: the score equations only need the mean.

    It is fitted on the claims of the training data (``data.claims``), with
    one row per policy with claims: response ``S / N`` (the mean amount of
    its claims) and weight ``N``, which gives the same estimates as one row
    per claim. Policies without claims carry no information on the amounts.
    `predict` returns the mean amount of one claim, ``mu``, for every policy,
    with or without claims; it does not read the claims or the exposure.

    **Data defects** (spec §13.9, D-127) are handled as in `PoissonGLM`,
    on the policies the model fits, its claiming policies: a numeric
    feature outside its logical range is treated as missing; a missing
    value is imputed with the lower median of the valid values (numeric
    columns) or the mode weighted by ``min(exposure, 1)`` (``vehicle_brand``,
    ``fuel``, ``region``) of the claiming policies; and a missing indicator
    ``missing[<column>]`` is appended to the design for each column with
    missing values among them (columns missing together share one). On data
    without defects these rules change nothing. A label outside its category
    list still raises ``ValueError``, and the rules never warn.

    Standard errors are robust: the sandwich with one score per policy
    (clustered by policy).
    The claims of one policy share its frailty ``Theta``, so with
    ``freq_sev_dependence`` not 0 they are dependent, and a covariance that
    treats them as independent would be too small; the gamma dispersion is
    not estimated and not needed.

    Needs the ``baselines`` extra (statsmodels).

    Raises
    ------
    ImportError
        If statsmodels is not installed.

    See Also
    --------
    PoissonGLM : The claim frequency on the same design.

    Notes
    -----
    A column that is zero for every training policy with claims (a
    categorical level without training policies, or whose training policies
    have no claims) has no estimate: its coefficient is 0 (the level is
    predicted like the reference level) and its entries of `covariance` are
    NaN; `fit` warns when the level has training policies. The gamma
    maximum-likelihood estimate exists and is unique whenever the design of
    the policies with claims has full rank, so there is no separation
    warning as for `PoissonGLM`. Training data without claims, or with no
    more policies with claims than estimable coefficients, is refused with a
    `ValueError`. With a design that is rank deficient for another reason,
    the coefficients are the minimum-norm solution and the whole
    `covariance` is NaN.

    The fit is statsmodels' IRLS. With heavy-tailed amounts (``tail_alpha``
    near 1) or a wide spread of the severity (a large
    ``sev_signal_strength``), IRLS, which is Fisher scoring without step
    control, can oscillate or diverge; the estimate is then computed by
    Newton's method with step halving (at most 100 steps), which converges to
    the same maximum, and `converged` and `n_iter` describe that iteration.

    The product of the predictions of a frequency model and of `GammaGLM` is
    a pure-premium prediction.

    Examples
    --------
    >>> from insbench import make_task
    >>> from insbench.baselines import GammaGLM
    >>> task = make_task(0, n_policies=50_000, dgp_seed=7, seed=42)
    >>> train, test = task.split()
    >>> model = GammaGLM().fit(train)
    >>> model
    GammaGLM()
    >>> model.converged, model.n_iter < 100, len(model.params)
    (True, True, 39)
    >>> model.columns[:4]
    ('intercept', 'driver_age', 'licence_years', 'bonus_malus')

    At level 0 the coefficients estimate the true ones. The fit rests on the
    policies with claims alone, which are few, so the standard errors are
    wide:

    >>> estimate, error = model.params["bonus_malus"], model.std_errors["bonus_malus"]
    >>> true = task.card().severity_linear_coefficients["bonus_malus"]
    >>> round(float(estimate), 2), round(float(error), 2), round(true, 2)
    (0.34, 0.11, 0.28)
    >>> bool(abs(error**2 - model.covariance.loc["bonus_malus", "bonus_malus"]) < 1e-12)
    True

    The prediction is the mean amount of one claim, for every policy:

    >>> prediction = model.predict(test)
    >>> prediction.shape == (len(test),), bool((prediction > 0).all())
    (True, True)
    >>> bool(task.evaluate_severity(prediction, on=test).score > 0.5)
    True
    """

    def __repr__(self) -> str:
        return "GammaGLM()"

    def _learn_design(self, X: pd.DataFrame, imputed: Mapping[str, BoolArray]) -> Design:  # noqa: N803
        return _LinearDesign(extra_numeric_columns(X), model=type(self).__name__)

    def fit(self, data: Dataset) -> Self:
        """Fit the model by gamma maximum likelihood on the training claims.

        Parameters
        ----------
        data : Dataset
            Training data with its claims (``data.claims``), as returned by
            `insbench.Task.split`. Only the policies with claims enter the
            fit, each with the mean amount of its claims and their number as
            weight.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`, or a column name of ``X`` is not a
            string.
        ValueError
            If the dataset has no claim counts (an unlabelled part), is empty,
            carries no claims table (``claims=None``) or has no claims, if it
            has no more policies with claims than estimable coefficients, if a
            feature the model uses is absent or has no valid value among the
            policies with claims, if a label is not in its category list, or if
            an extra numeric column has an infinite value.
        RuntimeError
            If the fit fails numerically.

        Warns
        -----
        RuntimeWarning
            If design columns are set to 0 because their training policies
            have no claims (the warning names them), or if the fit did not
            converge (see `converged`).

        Examples
        --------
        Only the policies with claims enter the fit. Dropping the others
        changes nothing:

        >>> import numpy as np
        >>> from insbench import Dataset, make_task
        >>> from insbench.baselines import GammaGLM
        >>> task = make_task(0, n_policies=20_000)
        >>> train, test = task.split()
        >>> keep = train.claim_count > 0
        >>> int(keep.sum()), len(train)
        (913, 16000)
        >>> claiming = Dataset(
        ...     policy_id=train.policy_id[keep],
        ...     X=train.X[keep],
        ...     exposure=train.exposure[keep],
        ...     claim_count=train.claim_count[keep],
        ...     claims=train.claims,
        ... )
        >>> all_policies, only_claiming = GammaGLM().fit(train), GammaGLM().fit(claiming)
        >>> bool(np.allclose(all_policies.params, only_claiming.params))
        True
        """
        name = type(self).__name__
        dataset = check_training_data(data, f"{name}.fit")
        if len(dataset) == 0:
            raise ValueError(f"{name}.fit needs at least one policy, but the dataset is empty")
        totals = claim_totals(dataset, name)
        counts = claim_counts(dataset, f"{name}.fit").astype(np.float64)
        if not counts.any():
            raise ValueError(
                f"{name}.fit needs at least one claim, but the {len(dataset):,} policies of "
                "the dataset have none: a severity model is fitted on claim amounts"
            )
        check_column_names(dataset.X, name)
        # The defect rules learn on the rows the model fits: the policies with claims.
        design = self._prepared_design(
            dataset.X, counts, dataset.exposure, rows=counts > 0.0, high_cardinality=False
        )
        result = fit_gamma(
            design.matrix(dataset.X), counts, totals, model=name, columns=design.columns
        )
        self._design, self._result, self._rules = design, result, design.rules
        return self

    def predict(self, data: Dataset) -> FloatArray:
        """Predict the mean amount of one claim of every policy.

        Parameters
        ----------
        data : Dataset
            Policies to predict for, with or without claims. Only ``data.X``
            is read: the claims, the claim counts and the exposure of `data`
            are not used, and ``data.claims`` may be ``None``.

        Returns
        -------
        numpy.ndarray
            float64 array of shape ``(len(data),)``, finite and strictly
            positive: the predicted severity ``mu`` of each policy, in the
            order of `data`.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        TypeError
            If `data` is not a `Dataset`.
        ValueError
            If a feature the model uses is absent, a label is not in its
            category list, or an extra numeric column has an infinite value.
            Missing and out-of-range values are imputed (spec §13.9).

        Examples
        --------
        Frequency times severity is a pure premium, the expected claim amount
        per year:

        >>> from insbench import make_task
        >>> from insbench.baselines import GammaGLM, PoissonGLM
        >>> task = make_task(0, n_policies=20_000)
        >>> train, test = task.split()
        >>> frequency = PoissonGLM().fit(train).predict(test)
        >>> severity = GammaGLM().fit(train).predict(test)
        >>> report = task.evaluate_pure_premium(frequency * severity, on=test)
        >>> round(report.score, 1)
        0.9
        """
        return super().predict(data)
