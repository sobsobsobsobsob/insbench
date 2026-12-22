"""The constant baseline."""

from typing import Self

import numpy as np

from insbench.baselines._base import (
    FloatArray,
    capped_exposure,
    check_dataset,
    check_target,
    check_training_data,
    claim_totals,
    not_fitted,
    training_arrays,
)
from insbench.task import Dataset, claim_counts

__all__ = ["Null"]


class Null:
    """Predict one constant of the training data for every policy.

    The constant depends on the `target` (spec §8.6, §10.8); each is the
    maximum-likelihood estimate of an intercept-only model of that target:

    | target           | constant                   | intercept-only model                       |
    | ---------------- | -------------------------- | ------------------------------------------ |
    | ``frequency``    | ``sum(N) / sum(exposure)`` | Poisson, offset ``log(exposure)``          |
    | ``severity``     | ``sum(S) / sum(N)``        | gamma, on the individual claims            |
    | ``pure_premium`` | ``sum(S) / sum(exposure)`` | Tweedie, ``S / exposure``, weight exposure |

    with ``N`` the claim counts and ``S`` the total claim amounts of the
    training policies. It is the reference every other model should beat. Its
    Score is at most 0: the Score is 0 for the best constant on the evaluated
    policies, which this model can only estimate.

    The exposure is read capped at one year, ``min(exposure, 1)`` (spec
    §13.9, rule 5): a recorded exposure above 1 is an artefact of the
    observed data (spec §13.5), whose claims were drawn over at most a year.
    Clean exposure is at most 1, so the cap changes nothing on data without
    exposure artefacts. The features are not read, so missing or invalid
    values do not matter.

    It needs no optional dependency.

    Parameters
    ----------
    target : str, default "frequency"
        What to predict: ``"frequency"`` (the annual claim frequency, scored
        by `insbench.Task.evaluate`), ``"severity"`` (the mean amount of one
        claim, `insbench.Task.evaluate_severity`) or ``"pure_premium"`` (the
        expected claim amount per year, `insbench.Task.evaluate_pure_premium`).
        Severity and pure premium need the claims of the training data
        (``data.claims``). Keyword only.

    Raises
    ------
    TypeError
        If `target` is not a string.
    ValueError
        If `target` is not one of the three names.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench import Dataset
    >>> from insbench.baselines import Null
    >>> train = Dataset(
    ...     policy_id=np.array([1, 2, 3, 4]),
    ...     X=pd.DataFrame({"driver_age": [23, 41, 67, 35]}),
    ...     exposure=np.array([1.0, 0.5, 0.25, 0.25]),
    ...     claim_count=np.array([0, 1, 0, 0]),
    ... )
    >>> model = Null().fit(train)
    >>> model.target, model.constant  # 1 claim in 2 years of exposure
    ('frequency', 0.5)
    >>> model.predict(train)
    array([0.5, 0.5, 0.5, 0.5])

    The mean claim amount and the pure premium need the claims:

    >>> from insbench import make_task
    >>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
    >>> train, test = task.split()
    >>> severity = Null(target="severity").fit(train)
    >>> severity
    Null(target='severity')
    >>> amount = train.claims["amount"].sum()
    >>> bool(np.isclose(severity.constant, amount / train.claim_count.sum(), rtol=1e-12))
    True
    >>> premium = Null(target="pure_premium").fit(train)
    >>> bool(np.isclose(premium.constant, amount / train.exposure.sum(), rtol=1e-12))
    True
    """

    _rate: float | None

    def __init__(self, *, target: str = "frequency") -> None:
        self._target = check_target(target, "Null")
        self._rate = None

    def __repr__(self) -> str:
        if self._target == "frequency":
            return "Null()"
        return f"Null(target={self._target!r})"

    @property
    def target(self) -> str:
        """What the model predicts: ``"frequency"``, ``"severity"`` or ``"pure_premium"``."""
        return self._target

    def fit(self, data: Dataset) -> Self:
        """Estimate the constant.

        Parameters
        ----------
        data : Dataset
            Training data; for the severity and the pure premium with its
            claims (``data.claims``), as returned by `insbench.Task.split`.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`.
        ValueError
            If the dataset has no claim counts (an unlabelled part), is empty
            or has no claims (the constant would be 0 or undefined, neither
            of which is a valid prediction), or if the target is the severity
            or the pure premium and the dataset carries no claims table
            (``claims=None``).

        Examples
        --------
        A frequency is a number of claims per year of exposure, not per
        policy. These four policies are at risk for two years in all, with one
        claim:

        >>> import numpy as np
        >>> import pandas as pd
        >>> from insbench import Dataset
        >>> from insbench.baselines import Null
        >>> train = Dataset(
        ...     policy_id=np.array([1, 2, 3, 4]),
        ...     X=pd.DataFrame({"driver_age": [23, 41, 67, 35]}),
        ...     exposure=np.array([0.5, 0.5, 0.25, 0.75]),
        ...     claim_count=np.array([0, 1, 0, 0]),
        ... )
        >>> Null().fit(train).constant
        0.5
        """
        dataset = check_training_data(data, "Null.fit")
        if self._target == "frequency":
            counts, exposure = training_arrays(dataset, "Null")
            self._rate = float(counts.sum() / exposure.sum())
            return self
        if len(dataset) == 0:
            raise ValueError("Null.fit needs at least one policy, but the dataset is empty")
        total = float(claim_totals(dataset, "Null").sum())
        n_claims = int(claim_counts(dataset, "Null.fit").sum())
        if n_claims == 0:
            what = (
                "the mean claim amount is undefined"
                if self._target == "severity"
                else "the pure premium would be 0, which is not a valid prediction"
            )
            raise ValueError(
                f"Null.fit needs at least one claim for the target {self._target!r}, but the "
                f"{len(dataset):,} policies of the dataset have none: {what}"
            )
        if self._target == "severity":
            denominator: float = n_claims
        else:
            denominator = float(capped_exposure(dataset.exposure).sum())
        self._rate = total / denominator
        return self

    def predict(self, data: Dataset) -> FloatArray:
        """Return the constant for every policy.

        Parameters
        ----------
        data : Dataset
            Policies to predict for; only their number is used.

        Returns
        -------
        numpy.ndarray
            float64 array of shape ``(len(data),)`` filled with `constant`.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        TypeError
            If `data` is not a `Dataset`.

        Examples
        --------
        New policies need no claim counts (``claim_count=None``):

        >>> import numpy as np
        >>> import pandas as pd
        >>> from insbench import Dataset
        >>> from insbench.baselines import Null
        >>> features = pd.DataFrame({"driver_age": [23, 41, 67]})
        >>> train = Dataset(np.array([1, 2, 3]), features, np.ones(3), np.array([0, 1, 2]))
        >>> model = Null().fit(train)
        >>> new = Dataset(np.array([4, 5]), features.iloc[:2], np.array([0.5, 1.0]), None)
        >>> model.predict(new)  # claims per year: the exposure is not multiplied in
        array([1., 1.])
        """
        constant = self.constant
        dataset = check_dataset(data, "Null.predict")
        return np.full(len(dataset), constant, dtype=np.float64)

    @property
    def constant(self) -> float:
        """The fitted constant: the prediction of the model's `target` for every policy.

        ``sum(N) / sum(exposure)`` for the frequency, ``sum(S) / sum(N)`` for
        the severity, ``sum(S) / sum(exposure)`` for the pure premium, with
        the exposure capped at 1.
        """
        if self._rate is None:
            raise not_fitted("Null")
        return self._rate
