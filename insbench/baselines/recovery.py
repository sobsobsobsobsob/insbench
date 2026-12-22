r"""Coefficient recovery: does a GLM find the true coefficients? (spec §8.4, §10.8, D-018).

When the truth is log-linear (the weight of the linear component is 1, as at
level 0), a Poisson GLM on the linear design is correctly specified for the
claim frequency, and a gamma GLM on the same design for the mean claim
amount; their coefficients estimate the true ones, which the card of the task
records (``linear_coefficients`` and ``severity_linear_coefficients``). The
helper here compares the two: per coefficient with robust standard errors,
and jointly with a Wald test

.. math::

    W = (\hat\beta - \beta)^\top \hat\Sigma^{-1} (\hat\beta - \beta)
    \;\sim\; \chi^2_p \quad \text{(asymptotically)}

where :math:`\hat\Sigma` is the sandwich covariance of the estimates. A
generator that draws its claim counts from the stated truth gives a p-value
that is uniform on (0, 1); a bias in the generator or in the fit drives it to
zero as the portfolio grows.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from insbench.baselines._base import check_target
from insbench.baselines.gamma import GammaGLM
from insbench.baselines.glm import PoissonGLM
from insbench.config import DEFECT_KNOBS
from insbench.portfolio import DESIGN_COLUMNS
from insbench.task import Task, unlabelled_error

__all__ = ["CoefficientRecovery", "coefficient_recovery"]


@dataclass(frozen=True, eq=False)
class CoefficientRecovery:
    """Fitted GLM coefficients against the true ones.

    Returned by `coefficient_recovery`, for the frequency (`PoissonGLM`) or
    the severity (`GammaGLM`).

    Parameters
    ----------
    table : pandas.DataFrame
        One row per coefficient of the model, indexed by design column, in the
        order of the model. Columns: ``estimate``, ``std_error`` (robust),
        ``true``, ``z`` (``(estimate - true) / std_error``) and ``within_2se``
        (``|z| <= 2``). A coefficient the training data do not identify (a
        categorical level without training policies, or whose training
        policies have no claims) has a NaN ``std_error`` and ``z`` and is not
        within 2 SE.
    share_within_2se : float
        Share of the identified coefficients within two standard errors of
        the truth. A diagnostic, not a criterion: about 95 % is expected, so
        with 39 coefficients "all within 2 SE" fails for most correct fits.
    wald : float
        The joint Wald statistic over the identified coefficients.
    df : int
        Its degrees of freedom: the number of identified coefficients.
    p_value : float
        Upper tail probability of `wald` under the chi-squared distribution
        with `df` degrees of freedom. Small values say that the estimates are
        further from the truth than sampling noise explains.
    target : str, default "frequency"
        Whose coefficients are compared: ``"frequency"`` or ``"severity"``.

    Examples
    --------
    >>> from insbench import make_task
    >>> from insbench.baselines import PoissonGLM, coefficient_recovery
    >>> task = make_task(0, n_policies=20_000)
    >>> recovery = coefficient_recovery(task, PoissonGLM().fit(task.data))
    >>> recovery.df, list(recovery.table.columns)
    (39, ['estimate', 'std_error', 'true', 'z', 'within_2se'])
    >>> bool(0.0 <= recovery.p_value <= 1.0)
    True
    """

    table: pd.DataFrame
    share_within_2se: float
    wald: float
    df: int
    p_value: float
    target: str = "frequency"

    def __str__(self) -> str:
        what = "" if self.target == "frequency" else f" ({self.target})"
        header = (
            f"coefficient recovery{what}: Wald = {self.wald:.2f} on {self.df} df, "
            f"p = {self.p_value:.4g}; {self.share_within_2se:.1%} of the coefficients "
            "within 2 SE"
        )
        return f"{header}\n{self.table.to_string(float_format=lambda value: f'{value:.5f}')}"


def coefficient_recovery(
    task: Task, model: PoissonGLM | GammaGLM | None = None, *, target: str = "frequency"
) -> CoefficientRecovery:
    """Compare the coefficients of a GLM with the true ones.

    Parameters
    ----------
    task : insbench.Task
        A task with a log-linear truth: the weight of the linear component
        must be 1, as at level 0, and the weights of the vehicle-model and
        postcode components 0.
    model : PoissonGLM or GammaGLM, optional
        A GLM fitted on data of `task`: a `PoissonGLM` for the frequency, a
        `GammaGLM` for the severity. By default a new one is fitted on the
        training part of ``task.split()``.
    target : str, default "frequency"
        ``"frequency"`` compares a `PoissonGLM` with
        ``task.card().linear_coefficients``; ``"severity"`` compares a
        `GammaGLM` with ``task.card().severity_linear_coefficients``
        (spec §10.8). Keyword only.

    Returns
    -------
    CoefficientRecovery
        Estimates, robust standard errors, true values and z-scores by design
        column, the share within 2 SE, and the joint Wald statistic with its
        degrees of freedom and p-value.

    Raises
    ------
    TypeError
        If `task` is not a `Task`, `target` is not a string, or `model` is
        not a `PoissonGLM` (frequency) or a `GammaGLM` (severity).
    ValueError
        If `target` is not ``"frequency"`` or ``"severity"``, the truth of
        `task` is not log-linear (a linear weight below 1, or a positive
        ``vehicle_model_weight`` or ``postcode_weight``), the claim amounts
        of `task` have infinite
        variance (``target="severity"`` with ``tail_prob > 0`` and
        ``tail_alpha <= 2``), the truth depends on the date
        (``target="frequency"`` with ``concept_drift > 0``,
        ``target="severity"`` with ``inflation > 0``), the task has data
        defects (a ``missing_rate``, ``error_rate``, ``duplicate_rate`` or
        ``exposure_error_rate`` above 0), or the covariance of the model is
        not available (a rank-deficient design). The task is checked before a
        model is fitted, so these errors need no statsmodels. Also if the
        training part to fit on has no claim counts (an unlabelled part,
        spec §14.10.2; the parts of ``task.split()`` always have them).
    RuntimeError
        If `model` is not fitted.
    ImportError
        If statsmodels is not installed and no model is given.

    Notes
    -----
    The true coefficients come from the card of the task
    (``task.card().linear_coefficients``, or
    ``task.card().severity_linear_coefficients`` for the severity) and are
    matched to the estimates by column name. Columns of the model that the
    truth does not use, namely the noise features ``aux_*`` and any other
    numeric column of ``X``, have the true coefficient 0 and take part in the
    test.

    A task whose linear weight is below 1 is refused: its truth (of the
    frequency and of the severity, which share the weights) has smooth or
    interaction parts that a GLM cannot represent, so the GLM coefficients
    converge to a projection of the truth, not to the coefficients of the
    linear component that the card records (the smooth part has a linear part
    of its own), and a comparison would always fail. So is a task with a
    positive ``vehicle_model_weight`` or ``postcode_weight`` (spec §12.6):
    both truths then carry vehicle-model or postcode effects outside the 39
    columns of the card's coefficients.

    Columns ``vehicle_model`` and ``postcode`` at weight 0 are redundant
    features: the default `PoissonGLM` is then the flat GLM (one indicator
    per level except one reference per brand or region), whose indicator
    columns have the true coefficient 0 and take part in the test like the
    noise features; the indicators that the flat GLM drops (for example
    levels without training claims) are unidentified and left out. `GammaGLM`
    ignores both columns, so the severity test runs as without them.

    Drift (spec §12.8): under ``concept_drift > 0`` the true frequency is the
    average of the rate over the policy's period, which depends on the start
    date and on the features through the slope of the log rate, so the
    frequency is refused; under ``inflation > 0`` the true severity carries
    the price index over the period, so the severity is refused.
    ``covariate_drift`` is accepted for both targets: the truth and the GLM's
    specification are unchanged, only the distribution of the design moves.
    So is the severity under ``concept_drift > 0`` at ``inflation`` 0:
    ``mu_true`` is then unchanged and the amounts of a policy follow the law
    of spec §10.4, so the estimating equations of `GammaGLM` stay unbiased at
    the true coefficients; only the claim weights move.

    Data defects (spec §13.9): a task with any defect knob above 0 is
    refused, whatever the target. Its models are fitted on the observed
    records (imputed values, input errors, copies, recorded exposure), so the
    observed design is not the design of the true coefficients, and a
    comparison would measure the defects, not the generator.

    Coefficients that the training data do not identify (NaN in the
    covariance of the model: a categorical level without training policies,
    or whose training policies have no claims) are left out of the test and
    reduce its degrees of freedom. Fitting the default model warns about the
    second case.

    The chi-squared reference distribution is asymptotic. With few claims per
    coefficient the sandwich covariance is too small and the test rejects too
    often. For the frequency the acceptance protocol of insbench uses
    portfolios of 200,000 policies (160,000 for training), which is enough.
    For the severity such a portfolio holds only about 9,000 training claims,
    at which the clustered Wald statistic is stochastically larger than
    chi-squared (measured size about 0.33 % at the 0.001 level on tuning
    worlds), so its chi-squared reference is approximate. The protocol
    therefore uses 1,000,000 policies for the severity (about 45,000 training
    claims), where the measured size is nominal.

    For the severity, the covariance of `GammaGLM` is clustered by policy, so
    the test keeps its size when the claims of a policy are dependent
    (``freq_sev_dependence`` not 0 with a positive ``frailty_var``). The
    severity truth is estimated from the claims only, roughly 0.05 to 0.1
    claims per policy at the level presets, so it needs more policies than
    the frequency for the same precision.

    The scores of the gamma fit are linear in the claim amounts, so the test
    needs amounts of finite variance: a task with a Pareto tail of index
    ``tail_alpha <= 2`` (and ``tail_prob > 0``) is refused, since the Wald
    statistic then has no chi-squared limit and its p-value means nothing.
    Just above 2 the variance is finite but the fourth moment is not, the
    sandwich covariance is noisy, and the test rejects somewhat more often
    than its level; so do very heavy frailties with strong dependence.

    Examples
    --------
    >>> from insbench import make_task
    >>> from insbench.baselines import PoissonGLM, coefficient_recovery
    >>> task = make_task(0, n_policies=20_000)
    >>> train, test = task.split()
    >>> model = PoissonGLM().fit(train)
    >>> recovery = coefficient_recovery(task, model)
    >>> recovery.table.index[:4].tolist()
    ['intercept', 'driver_age', 'licence_years', 'bonus_malus']
    >>> bool(recovery.wald >= 0.0), recovery.df
    (True, 39)

    The severity, with a `GammaGLM` fitted on the training claims:

    >>> severity = coefficient_recovery(task, target="severity")
    >>> severity.target, severity.df
    ('severity', 39)
    >>> bool(severity.table.loc["intercept", "true"] > 7.0)  # log of about 2,000
    True
    """
    if not isinstance(task, Task):
        raise TypeError(f"task must be an insbench Task, got {type(task).__name__}")
    target = check_target(target, "coefficient_recovery")
    if target == "pure_premium":
        raise ValueError(
            "coefficient_recovery: target must be 'frequency' or 'severity', got "
            "'pure_premium': there is no GLM of the pure premium to compare; recover the "
            "frequency and the severity coefficients separately"
        )
    weights = task.knobs["weights"]
    if float(weights[0]) != 1.0:
        raise ValueError(
            "coefficient recovery needs a log-linear truth (weights = (1, 0, 0), as at level "
            f"0), but this task has weights = {tuple(weights)}: the truth then has terms "
            "outside the linear design, so a GLM's coefficients have no true values to compare"
        )
    # Spec §12.6: positive vehicle-model or postcode effects are outside the 39 columns of the
    # card's coefficients, for the frequency and for the severity (they share the weights).
    positive = [
        f"{name} = {float(task.knobs[name])!r}"
        for name in ("vehicle_model_weight", "postcode_weight")
        if float(task.knobs[name]) > 0.0
    ]
    if positive:
        raise ValueError(
            "coefficient recovery needs a log-linear truth without vehicle-model and postcode "
            f"effects (vehicle_model_weight = postcode_weight = 0), but this task has "
            f"{' and '.join(positive)}: the truth of the {target} then has terms outside the "
            "linear design, so a GLM's coefficients have no true values to compare"
        )
    # Spec §12.8: under concept drift the frequency truth is a period average, and under
    # inflation mu_true carries the period factor F_i; both depend on the date. Covariate drift
    # is accepted for both targets, and concept drift for the severity at inflation 0.
    concept_drift, inflation = float(task.knobs["concept_drift"]), float(task.knobs["inflation"])
    if target == "frequency" and concept_drift > 0.0:
        raise ValueError(
            "coefficient recovery of the frequency needs a truth that is log-linear in the "
            f"design (concept_drift = 0), but this task has concept_drift = {concept_drift!r}: "
            "the period-average frequency then depends on the start date and, through the "
            "slope of the log rate, on the features outside the linear design"
        )
    if target == "severity" and inflation > 0.0:
        raise ValueError(
            "coefficient recovery of the severity needs a mean claim amount that does not "
            f"depend on the date (inflation = 0), but this task has inflation = {inflation!r}: "
            "mu_true then carries the price index over the policy's period"
        )
    tail_prob, tail_alpha = float(task.knobs["tail_prob"]), float(task.knobs["tail_alpha"])
    if target == "severity" and tail_prob > 0.0 and tail_alpha <= 2.0:
        raise ValueError(
            "coefficient recovery of the severity needs claim amounts of finite variance "
            f"(tail_prob = 0 or tail_alpha > 2), but this task has tail_prob = {tail_prob!r} "
            f"and tail_alpha = {tail_alpha!r}: the Wald test then has no chi-squared limit"
        )
    # Spec §13.9: the observed records of a task with defects are not the design of the truth.
    # The knobs are read with a default, so that a task of a version without them qualifies.
    knobs = task.knobs
    defects = [
        f"{name} = {float(knobs.get(name, 0.0))!r}"
        for name in DEFECT_KNOBS
        if float(knobs.get(name, 0.0)) > 0.0
    ]
    if defects:
        raise ValueError(
            "coefficient recovery needs data without defects (missing_rate = error_rate = "
            "duplicate_rate = exposure_error_rate = 0), but this task has "
            f"{', '.join(defects)}: the observed design is not the design of the true "
            "coefficients"
        )
    expected: type[PoissonGLM] | type[GammaGLM] = PoissonGLM if target == "frequency" else GammaGLM
    if model is None:
        train, _ = task.split()
        if train.claim_count is None:  # spec §14.10.2; a split part of a task has counts
            raise unlabelled_error("coefficient_recovery")
        model = expected().fit(train)
    elif not isinstance(model, expected):
        where = "" if target == "frequency" else f" for target={target!r}"
        raise TypeError(
            f"model must be a fitted {expected.__name__}{where}, got {type(model).__name__}"
        )

    columns = model.columns
    estimate = np.asarray(model.params.to_numpy(), dtype=np.float64)
    covariance = np.asarray(model.covariance.to_numpy(), dtype=np.float64)
    card = task.card()
    truth = card.linear_coefficients if target == "frequency" else card.severity_linear_coefficients
    missing = [name for name in DESIGN_COLUMNS if name not in columns]
    if missing:
        raise ValueError(f"the model lacks the design columns {missing}")
    true = np.array([truth.get(name, 0.0) for name in columns], dtype=np.float64)

    variance = np.diag(covariance)
    # An unidentified coefficient has a NaN row and column; the others must be finite.
    identified = np.isfinite(variance) & (variance > 0.0)
    if not (identified.any() and np.isfinite(covariance[np.ix_(identified, identified)]).all()):
        raise ValueError(
            "the covariance of the model is not available (a rank-deficient design), so the "
            "coefficients cannot be compared with the truth"
        )
    std_error = np.full(estimate.shape, np.nan, dtype=np.float64)
    std_error[identified] = np.sqrt(variance[identified])
    z = np.full(estimate.shape, np.nan, dtype=np.float64)
    z[identified] = (estimate[identified] - true[identified]) / std_error[identified]
    within = np.zeros(estimate.shape, dtype=np.bool_)
    within[identified] = np.abs(z[identified]) <= 2.0

    # The statistic in terms of z-scores and the correlation matrix: the same number as
    # d' inv(Sigma) d, without the widely different scales of the coefficients.
    scale = std_error[identified]
    correlation = covariance[np.ix_(identified, identified)] / np.outer(scale, scale)
    try:
        solved = np.linalg.solve(correlation, z[identified])
    except np.linalg.LinAlgError as error:
        raise ValueError(f"the covariance of the model is singular: {error}") from None
    wald = float(z[identified].dot(solved))
    df = int(np.count_nonzero(identified))
    if not (np.isfinite(wald) and wald >= 0.0):
        raise ValueError("the covariance of the model is not positive definite")

    table = pd.DataFrame(
        {
            "estimate": estimate,
            "std_error": std_error,
            "true": true,
            "z": z,
            "within_2se": within,
        },
        index=pd.Index(columns, dtype=object),
    )
    return CoefficientRecovery(
        table=table,
        share_within_2se=float(np.count_nonzero(within) / df),
        wald=wald,
        df=df,
        p_value=float(stats.chi2.sf(wald, df)),
        target=target,
    )
