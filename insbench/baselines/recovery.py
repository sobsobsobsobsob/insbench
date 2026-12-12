r"""Coefficient recovery: does a GLM find the true coefficients? (spec §8.4, D-018).

When the truth is log-linear (the weight of the linear component is 1, as at
level 0), a Poisson GLM on the linear design is correctly specified, and its
coefficients estimate the true ones, which the card of the task records. The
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

from insbench.baselines.glm import PoissonGLM
from insbench.portfolio import DESIGN_COLUMNS
from insbench.task import Task

__all__ = ["CoefficientRecovery", "coefficient_recovery"]


@dataclass(frozen=True, eq=False)
class CoefficientRecovery:
    """Fitted GLM coefficients against the true ones.

    Returned by `coefficient_recovery`.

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

    def __str__(self) -> str:
        header = (
            f"coefficient recovery: Wald = {self.wald:.2f} on {self.df} df, "
            f"p = {self.p_value:.4g}; {self.share_within_2se:.1%} of the coefficients "
            "within 2 SE"
        )
        return f"{header}\n{self.table.to_string(float_format=lambda value: f'{value:.5f}')}"


def coefficient_recovery(task: Task, model: PoissonGLM | None = None) -> CoefficientRecovery:
    """Compare the coefficients of a Poisson GLM with the true ones.

    Parameters
    ----------
    task : insbench.Task
        A task with a log-linear truth: the weight of the linear component
        must be 1, as at level 0.
    model : PoissonGLM, optional
        A GLM fitted on data of `task`. By default a new `PoissonGLM` is
        fitted on the training part of ``task.split()``.

    Returns
    -------
    CoefficientRecovery
        Estimates, robust standard errors, true values and z-scores by design
        column, the share within 2 SE, and the joint Wald statistic with its
        degrees of freedom and p-value.

    Raises
    ------
    TypeError
        If `task` is not a `Task` or `model` is not a `PoissonGLM`.
    ValueError
        If the truth of `task` is not log-linear, or the covariance of the
        model is not available (a rank-deficient design). The truth is
        checked before a model is fitted, so this error needs no statsmodels.
    RuntimeError
        If `model` is not fitted.
    ImportError
        If statsmodels is not installed and no model is given.

    Notes
    -----
    The true coefficients come from the card of the task
    (``task.card().linear_coefficients``) and are matched to the estimates by
    column name. Columns of the model that the truth does not use, namely the
    noise features ``aux_*`` and any other numeric column of ``X``, have the
    true coefficient 0 and take part in the test.

    A task whose linear weight is below 1 is refused: its truth has smooth or
    interaction parts that a GLM cannot represent, so the GLM coefficients
    converge to a projection of the truth, not to the coefficients of the
    linear component that the card records (the smooth part has a linear part
    of its own), and a comparison would always fail.

    Coefficients that the training data do not identify (NaN in the
    covariance of the model: a categorical level without training policies,
    or whose training policies have no claims) are left out of the test and
    reduce its degrees of freedom. Fitting the default model warns about the
    second case.

    The chi-squared reference distribution is asymptotic. With few claims per
    coefficient the sandwich covariance is too small and the test rejects too
    often; the acceptance protocol of insbench uses 160,000 training policies.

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
    """
    if not isinstance(task, Task):
        raise TypeError(f"task must be an insbench Task, got {type(task).__name__}")
    weights = task.knobs["weights"]
    if float(weights[0]) != 1.0:
        raise ValueError(
            "coefficient recovery needs a log-linear truth (weights = (1, 0, 0), as at level "
            f"0), but this task has weights = {tuple(weights)}: the truth then has terms "
            "outside the linear design, so a GLM's coefficients have no true values to compare"
        )
    if model is None:
        train, _ = task.split()
        model = PoissonGLM().fit(train)
    elif not isinstance(model, PoissonGLM):
        raise TypeError(f"model must be a fitted PoissonGLM, got {type(model).__name__}")

    columns = model.columns
    estimate = np.asarray(model.params.to_numpy(), dtype=np.float64)
    covariance = np.asarray(model.covariance.to_numpy(), dtype=np.float64)
    truth = task.card().linear_coefficients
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
    )
