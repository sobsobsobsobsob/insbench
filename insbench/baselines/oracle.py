"""The oracle: the truth presented as a model."""

from typing import Final, Self

import numpy as np

from insbench.baselines._base import (
    FloatArray,
    check_dataset,
    check_target,
    check_training_data,
)
from insbench.task import Dataset, Task

__all__ = ["Oracle"]

_TRUTH: Final[dict[str, str]] = {
    "frequency": "lambda_true",
    "severity": "mu_true",
    "pure_premium": "pp_true",
}
"""The column of `insbench.Task.truth` that the oracle returns, by target."""


class Oracle:
    """The best possible model: it predicts the truth of its target.

    By default the true frequency ``lambda_true``; with ``target="severity"``
    the true mean claim amount ``mu_true`` and with ``target="pure_premium"``
    the true pure premium ``pp_true`` (the columns of `insbench.Task.truth`).

    The oracle is a check of the metrics and the upper end of every
    comparison: its Excess is exactly 0 and its Score exactly 1. No model that
    sees only the features can do better, and the unobserved heterogeneity of
    the claims is noise for the oracle as well.

    Unlike a real model, the oracle does not learn from the data and does not
    read ``X``: it looks the truth up in the task by ``policy_id``. It
    therefore predicts only for datasets of its own task.

    Parameters
    ----------
    task : insbench.Task
        The task whose truth the oracle returns.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"pure_premium"``. Keyword only.

    Raises
    ------
    TypeError
        If `task` is not a `Task` or `target` is not a string.
    ValueError
        If `target` is not one of the three names.

    Examples
    --------
    >>> from insbench import make_task
    >>> from insbench.baselines import Oracle
    >>> task = make_task(0, n_policies=1_000)
    >>> train, test = task.split()
    >>> report = task.evaluate(Oracle(task).fit(train).predict(test), on=test)
    >>> report.excess, report.score
    (0.0, 1.0)
    >>> severity = Oracle(task, target="severity")
    >>> severity, severity.target
    (Oracle(target='severity'), 'severity')
    >>> task.evaluate_severity(severity.predict(test), on=test).score
    1.0
    >>> premium = Oracle(task, target="pure_premium").predict(test)
    >>> task.evaluate_pure_premium(premium, on=test).score
    1.0
    """

    def __init__(self, task: Task, *, target: str = "frequency") -> None:
        if not isinstance(task, Task):
            raise TypeError(
                f"Oracle needs the Task whose truth it returns, got {type(task).__name__}"
            )
        self._task = task
        self._target = check_target(target, "Oracle")

    def __repr__(self) -> str:
        if self._target == "frequency":
            return "Oracle()"
        return f"Oracle(target={self._target!r})"

    @property
    def target(self) -> str:
        """What the oracle predicts: ``"frequency"``, ``"severity"`` or ``"pure_premium"``."""
        return self._target

    def fit(self, data: Dataset) -> Self:
        """Do nothing: the oracle already knows the truth.

        Parameters
        ----------
        data : Dataset
            A dataset of the oracle's task. It is checked, not used.

        Returns
        -------
        Self
            The oracle, so that ``Oracle(task).fit(train).predict(test)`` works
            like any other model. Calling `fit` is optional.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`.
        ValueError
            If `data` has no claim counts (an unlabelled part: there is
            nothing to fit on, spec §14.10.2) or does not belong to the
            oracle's task.

        Examples
        --------
        >>> from insbench import make_task
        >>> from insbench.baselines import Oracle
        >>> task = make_task(0, n_policies=2_000)
        >>> train, test = task.split()
        >>> fitted, unfitted = Oracle(task).fit(train), Oracle(task)
        >>> bool((fitted.predict(test) == unfitted.predict(test)).all())  # nothing was learned
        True
        """
        self._task.truth(check_training_data(data, "Oracle.fit"))
        return self

    def predict(self, data: Dataset) -> FloatArray:
        """Return the truth of the oracle's target for every policy of `data`.

        Parameters
        ----------
        data : Dataset
            A dataset of the oracle's task: the policies are identified by
            ``policy_id``. An unlabelled part of the task works too.

        Returns
        -------
        numpy.ndarray
            float64 array of shape ``(len(data),)``: ``lambda_true`` (the
            true annual claim frequency), ``mu_true`` (the true mean claim
            amount) or ``pp_true`` (the true pure premium per year) of exactly
            those policies, in the order of `data`.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`.
        ValueError
            If `data` does not belong to the oracle's task.

        Examples
        --------
        The claims scatter around the expected number, so even the true
        frequency does not reproduce the claims that were observed:

        >>> from insbench import make_task
        >>> from insbench.baselines import Oracle
        >>> task = make_task(0, n_policies=2_000)
        >>> train, test = task.split()
        >>> frequency = Oracle(task).predict(test)
        >>> bool((frequency == task.truth(test)["lambda_true"]).all())
        True
        >>> round(float((frequency * test.exposure).sum())), int(test.claim_count.sum())
        (24, 30)
        """
        truth = self._task.truth(check_dataset(data, "Oracle.predict"))
        return np.asarray(truth[_TRUTH[self._target]].to_numpy(), dtype=np.float64)
