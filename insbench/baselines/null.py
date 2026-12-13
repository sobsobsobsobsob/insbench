"""The constant baseline."""

from typing import Self

import numpy as np

from insbench.baselines._base import FloatArray, check_dataset, not_fitted, training_arrays
from insbench.task import Dataset

__all__ = ["Null"]


class Null:
    """Predict the observed claim frequency of the training data for every policy.

    The constant is ``sum(claim_count) / sum(exposure)``, the maximum-likelihood
    estimate of an intercept-only Poisson model with offset ``log(exposure)``.
    It is the reference every other model should beat. Its Score is slightly
    below 0: the Score is 0 for the best constant on the evaluated policies,
    which this model can only estimate (D-017).

    It needs no optional dependency.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench.baselines import Null
    >>> from insbench.task import Dataset
    >>> train = Dataset(
    ...     policy_id=np.array([1, 2, 3, 4]),
    ...     X=pd.DataFrame({"driver_age": [23, 41, 67, 35]}),
    ...     exposure=np.array([1.0, 0.5, 0.25, 0.25]),
    ...     claim_count=np.array([0, 1, 0, 0]),
    ... )
    >>> model = Null().fit(train)
    >>> model.rate
    0.5
    >>> model.predict(train)
    array([0.5, 0.5, 0.5, 0.5])
    """

    _rate: float | None

    def __init__(self) -> None:
        self._rate = None

    def __repr__(self) -> str:
        return "Null()"

    def fit(self, data: Dataset) -> Self:
        """Estimate the constant frequency.

        Parameters
        ----------
        data : Dataset
            Training data.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`.
        ValueError
            If the dataset is empty or has no claims (the estimate would be 0,
            which is not a valid frequency).
        """
        dataset = check_dataset(data, "Null.fit")
        counts, exposure = training_arrays(dataset, "Null")
        self._rate = float(counts.sum() / exposure.sum())
        return self

    def predict(self, data: Dataset) -> FloatArray:
        """Return the constant frequency for every policy.

        Parameters
        ----------
        data : Dataset
            Policies to predict for; only their number is used.

        Returns
        -------
        numpy.ndarray
            float64 array of shape ``(len(data),)`` filled with `rate`.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        TypeError
            If `data` is not a `Dataset`.
        """
        rate = self.rate
        dataset = check_dataset(data, "Null.predict")
        return np.full(len(dataset), rate, dtype=np.float64)

    @property
    def rate(self) -> float:
        """The fitted annual claim frequency, ``sum(claim_count) / sum(exposure)``."""
        if self._rate is None:
            raise not_fitted("Null")
        return self._rate
