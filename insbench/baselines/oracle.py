"""The oracle: the true frequency presented as a model."""

from typing import Self

import numpy as np

from insbench.baselines._base import FloatArray, check_dataset
from insbench.task import Dataset, Task

__all__ = ["Oracle"]


class Oracle:
    """The best possible model: it predicts the true frequency ``lambda_true``.

    The oracle is a check of the metrics and the upper end of every
    comparison: its Excess is exactly 0 and its Score exactly 1. No model that
    sees only the features can do better, and the unobserved heterogeneity of
    the claim counts is noise for the oracle as well.

    Unlike a real model, the oracle does not learn from the data and does not
    read ``X``: it looks the truth up in the task by ``policy_id``. It
    therefore predicts only for datasets of its own task.

    Parameters
    ----------
    task : insbench.Task
        The task whose truth the oracle returns.

    Raises
    ------
    TypeError
        If `task` is not a `Task`.

    Examples
    --------
    >>> from insbench import make_task
    >>> from insbench.baselines import Oracle
    >>> task = make_task(0, n_policies=1_000)
    >>> train, test = task.split()
    >>> report = task.evaluate(Oracle(task).fit(train).predict(test), on=test)
    >>> report.excess, report.score
    (0.0, 1.0)
    """

    def __init__(self, task: Task) -> None:
        if not isinstance(task, Task):
            raise TypeError(
                f"Oracle needs the Task whose truth it returns, got {type(task).__name__}"
            )
        self._task = task

    def __repr__(self) -> str:
        return "Oracle()"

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
            If `data` does not belong to the oracle's task.
        """
        self._task.truth(check_dataset(data, "Oracle.fit"))
        return self

    def predict(self, data: Dataset) -> FloatArray:
        """Return the true annual claim frequency of every policy of `data`.

        Parameters
        ----------
        data : Dataset
            A dataset of the oracle's task: the policies are identified by
            ``policy_id``.

        Returns
        -------
        numpy.ndarray
            float64 array of shape ``(len(data),)``: ``lambda_true`` of exactly
            those policies, in the order of `data`.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`.
        ValueError
            If `data` does not belong to the oracle's task.
        """
        truth = self._task.truth(check_dataset(data, "Oracle.predict"))
        return np.asarray(truth["lambda_true"].to_numpy(), dtype=np.float64)
