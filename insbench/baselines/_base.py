"""Shared pieces of the baseline models: the model protocols, targets and input handling."""

import difflib
import importlib
from types import ModuleType
from typing import Final, Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt
import pandas as pd

from insbench.portfolio import FEATURES, HIGH_CARDINALITY_FEATURES
from insbench.task import Dataset, claim_counts, unlabelled_error

FloatArray = npt.NDArray[np.float64]

INSTALL_HINT: Final = "pip install 'insbench[baselines]'"

EXPOSURE_CAP: Final = 1.0
"""Largest exposure a baseline reads, in years (spec §13.9, rule 5; D-141).

A recorded exposure above one year is an artefact of the observed data (a
short period recorded with the annual term, or an overlap with an adjacent
term, spec §13.5): the claims of the record were drawn over at most one year.
Every baseline therefore reads ``min(exposure, 1)``. Clean exposure is at most
1, where the cap changes no value.
"""

# exp() of a float64 is finite and positive for arguments within about +-708. Log rates
# are clipped to this band so that a prediction is always a positive finite number;
# no sensible prediction is affected (exp(-700) is about 1e-304 claims per year).
_MAX_LOG_RATE: Final = 700.0

TARGETS: Final[tuple[str, ...]] = ("frequency", "severity", "pure_premium")
"""The quantities a model can predict, in the order of spec §10.7.

``"frequency"``: the annual claim frequency (scored by `insbench.Task.evaluate`);
``"severity"``: the mean amount of one claim (`insbench.Task.evaluate_severity`);
``"pure_premium"``: the expected total claim amount per year of exposure
(`insbench.Task.evaluate_pure_premium`).
"""


@runtime_checkable
class Model(Protocol):
    """The interface of every model of `insbench.baselines`: ``fit`` and ``predict``.

    A model predicts one of three targets: the annual claim frequency
    (`FrequencyModel`), the mean claim amount or the annual pure premium. The
    two methods are the same for all of them; only the meaning of the
    prediction differs. No base class is needed: any object with these two
    methods qualifies, so ``isinstance`` checks only that the methods exist,
    not which target the model predicts.

    Rules
    -----
    * ``fit(data)`` learns from a training `insbench.Dataset` and returns the
      model itself, so that ``Model().fit(train).predict(test)`` works. A
      severity or pure-premium model reads the individual claims of the
      training policies, ``data.claims``.
    * ``predict(data)`` returns one prediction per policy of `data`, in the
      order of the dataset: a float64 array of shape ``(len(data),)`` with
      finite, strictly positive values. It reads only ``data.X``. A
      frequency or pure-premium prediction is per year of exposure; the
      exposure is never multiplied in.

    | target       | prediction                  | scored by                      |
    | ------------ | --------------------------- | ------------------------------ |
    | frequency    | claims per year             | ``Task.evaluate``              |
    | severity     | mean amount of one claim    | ``Task.evaluate_severity``     |
    | pure premium | total claim amount per year | ``Task.evaluate_pure_premium`` |

    The product of a frequency and a severity prediction is a pure-premium
    prediction.

    Examples
    --------
    >>> from insbench import make_task
    >>> from insbench.baselines import Model, Null
    >>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
    >>> train, test = task.split()
    >>> model = Null(target="severity").fit(train)  # the mean claim amount of train
    >>> isinstance(model, Model)
    True
    >>> bool(task.evaluate_severity(model.predict(test), on=test).score <= 0.0)
    True
    """

    def fit(self, data: Dataset) -> Self:
        """Learn from a training dataset and return the model itself.

        Parameters
        ----------
        data : insbench.Dataset
            The training policies, for example the first part that
            `insbench.Task.split` returns.

        Returns
        -------
        Self
            The model, now fitted, so that a prediction can follow in the same
            line.

        Examples
        --------
        >>> from insbench import make_task
        >>> from insbench.baselines import Null
        >>> task = make_task(0, n_policies=2_000)
        >>> train, test = task.split()
        >>> model = Null(target="severity")  # the mean claim amount of the training policies
        >>> model.fit(train) is model
        True
        >>> round(model.constant), round(float(train.claims["amount"].mean()))
        (1584, 1584)
        """
        ...

    def predict(self, data: Dataset) -> FloatArray:
        """Return the prediction of the model's target for every policy of `data`.

        Parameters
        ----------
        data : insbench.Dataset
            The policies to predict for. Only ``data.X`` may be read.

        Returns
        -------
        numpy.ndarray
            float64 array of shape ``(len(data),)`` in the order of `data`,
            finite and strictly positive.

        Examples
        --------
        A pure premium is an amount per year. The risk premium of a policy is
        the pure premium times its exposure:

        >>> from insbench import make_task
        >>> from insbench.baselines import Null
        >>> task = make_task(0, n_policies=2_000)
        >>> train, test = task.split()
        >>> pure_premium = Null(target="pure_premium").fit(train).predict(test)
        >>> pure_premium.shape, pure_premium.dtype.name
        ((400,), 'float64')
        >>> risk_premium = pure_premium * test.exposure
        >>> bool((risk_premium <= pure_premium).all())  # no policy runs longer than a year
        True
        """
        ...


@runtime_checkable
class FrequencyModel(Model, Protocol):
    """The interface of a claim-frequency model: ``fit`` and ``predict``.

    Every frequency baseline of `insbench.baselines` implements it, and a
    model of your own can be used wherever a baseline is used if it does too.
    No base class is needed: any object with these two methods qualifies.

    Rules
    -----
    * ``fit(data)`` learns from ``data.X``, ``data.exposure`` and
      ``data.claim_count`` and returns the model itself, so that
      ``Model().fit(train).predict(test)`` works.
    * ``predict(data)`` returns one **annual claim frequency** per policy of
      `data`, in the order of the dataset: a float64 array of shape
      ``(len(data),)`` with finite, strictly positive values. It is a rate per
      unit of exposure, not an expected number of claims: the exposure is used
      when fitting (as an offset, or by modelling ``claim_count / exposure``
      with exposure weights) and is **not** multiplied in when predicting.
      ``Task.evaluate`` accounts for the exposure itself.
    * ``predict`` reads only ``data.X``; it must not depend on the claim
      counts or the exposure of the dataset it predicts for.

    `Model` is the same protocol for any target (frequency, severity or pure
    premium); a frequency model is a `Model` whose prediction is an annual
    claim frequency.

    Examples
    --------
    A model that predicts the observed frequency of each fuel type:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench import Dataset
    >>> from insbench.baselines import FrequencyModel
    >>> class FuelFrequency:
    ...     def fit(self, data):
    ...         table = pd.DataFrame(
    ...             {"fuel": data.X["fuel"], "e": data.exposure, "n": data.claim_count}
    ...         )
    ...         sums = table.groupby("fuel")[["n", "e"]].sum()
    ...         self.rate = sums["n"] / sums["e"]
    ...         return self
    ...
    ...     def predict(self, data):
    ...         return data.X["fuel"].map(self.rate).to_numpy(dtype=np.float64)
    >>> train = Dataset(
    ...     policy_id=np.arange(1, 5),
    ...     X=pd.DataFrame({"fuel": ["petrol", "petrol", "diesel", "diesel"]}),
    ...     exposure=np.array([1.0, 1.0, 0.5, 0.5]),
    ...     claim_count=np.array([0, 1, 1, 0]),
    ... )
    >>> model = FuelFrequency().fit(train)
    >>> isinstance(model, FrequencyModel)
    True
    >>> model.predict(train)
    array([0.5, 0.5, 1. , 1. ])
    """

    def fit(self, data: Dataset) -> Self:
        """Learn from a training dataset and return the model itself.

        Parameters
        ----------
        data : insbench.Dataset
            The training policies with their claim counts and exposure, for
            example the first part that `insbench.Task.split` returns.

        Returns
        -------
        Self
            The model, now fitted, so that a prediction can follow in the same
            line.

        Examples
        --------
        The constant model learns one number, the claims per year of exposure:

        >>> from insbench import make_task
        >>> from insbench.baselines import Null
        >>> task = make_task(0, n_policies=2_000)
        >>> train, test = task.split()
        >>> model = Null().fit(train)
        >>> per_year = train.claim_count.sum() / train.exposure.sum()
        >>> bool(abs(model.constant - per_year) < 1e-12)
        True
        >>> per_policy = train.claim_count.mean()  # smaller: many policies run less than a year
        >>> round(float(per_year), 3), round(float(per_policy), 3)
        (0.119, 0.066)
        """
        ...

    def predict(self, data: Dataset) -> FloatArray:
        """Return the predicted annual claim frequency of every policy of `data`.

        Parameters
        ----------
        data : insbench.Dataset
            The policies to predict for. Only ``data.X`` may be read.

        Returns
        -------
        numpy.ndarray
            float64 array of shape ``(len(data),)`` in the order of `data`:
            claims per year of exposure, finite and strictly positive.

        Examples
        --------
        The prediction is a rate per year. Multiply it by the exposure to get
        the expected number of claims of a policy:

        >>> from insbench import make_task
        >>> from insbench.baselines import Null
        >>> task = make_task(0, n_policies=2_000)
        >>> train, test = task.split()
        >>> frequency = Null().fit(train).predict(test)
        >>> expected_claims = frequency * test.exposure
        >>> round(float(expected_claims.sum())), int(test.claim_count.sum())
        (26, 30)
        """
        ...


def optional_import(module: str, model: str) -> ModuleType:
    """Import an optional dependency, or explain how to install it.

    Parameters
    ----------
    module : str
        Dotted name of the module to import, e.g. ``"statsmodels.genmod.families"``.
    model : str
        Name of the baseline that needs it, for the error message.

    Returns
    -------
    module
        The imported module.

    Raises
    ------
    ImportError
        If the module cannot be imported. The message names the missing package
        and the ``baselines`` extra that provides it.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        package = module.partition(".")[0]
        raise ImportError(
            f"{model} needs the optional dependency {package!r}, which could not be imported "
            f"({error}). Install the baseline models with: {INSTALL_HINT}"
        ) from error


def check_target(target: object, model: str) -> str:
    """Return `target` if it names one of `TARGETS`, otherwise raise.

    Parameters
    ----------
    target : object
        The ``target`` argument of a model.
    model : str
        Name of the model, for the error message.

    Raises
    ------
    TypeError
        If `target` is not a ``str``.
    ValueError
        If `target` is not one of `TARGETS`; the message names the closest one.

    Examples
    --------
    >>> from insbench.baselines._base import check_target
    >>> check_target("severity", "Null")
    'severity'
    >>> check_target("Severity", "Null")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: Null: target must be one of ..., got 'Severity' (did you mean 'severity'?)
    """
    allowed = ", ".join(map(repr, TARGETS))
    if not isinstance(target, str):
        raise TypeError(f"{model}: target must be a str, one of {allowed}, got {target!r}")
    name = str(target)  # a numpy.str_ becomes a plain str
    if name not in TARGETS:
        # Case-insensitive similarity, as for severity_family (D-073); a tie goes to the first.
        closest = max(
            TARGETS, key=lambda each: difflib.SequenceMatcher(None, name.lower(), each).ratio()
        )
        raise ValueError(
            f"{model}: target must be one of {allowed}, got {target!r} (did you mean {closest!r}?)"
        )
    return name


def claim_totals(data: Dataset, model: str) -> FloatArray:
    """Return the total claim amount ``S`` of every policy of a training dataset.

    ``S[i]`` is the sum of the amounts in ``data.claims`` of policy ``i``
    (in the order of the claims), 0 for a policy without claims.

    Raises
    ------
    ValueError
        If the dataset carries no claims (``data.claims is None``).
    """
    claims = data.claims
    if claims is None:
        raise ValueError(
            f"{model}.fit needs the individual claims of the training policies, but the "
            "dataset has claims=None; the datasets of Task.data and Task.split carry them "
            "(Dataset.claims)"
        )
    # The policy_id of a dataset with claims are unique, and every claim belongs to one.
    position = pd.Index(data.policy_id).get_indexer(claims["policy_id"].to_numpy())
    totals = np.bincount(
        position, weights=claims["amount"].to_numpy(dtype=np.float64), minlength=len(data)
    )
    return np.asarray(totals, dtype=np.float64)


def not_fitted(model: str) -> RuntimeError:
    """Return the error raised when a model is used before ``fit``."""
    return RuntimeError(f"this {model} is not fitted yet: call fit(train) first")


def check_dataset(data: object, where: str) -> Dataset:
    """Return `data` if it is a `Dataset`, otherwise raise a ``TypeError``.

    Parameters
    ----------
    data : object
        The argument of ``fit`` or ``predict``.
    where : str
        ``"<Model>.fit"`` or ``"<Model>.predict"``, for the error message.
    """
    if not isinstance(data, Dataset):
        raise TypeError(
            f"{where} expects an insbench Dataset (as returned by Task.split), "
            f"got {type(data).__name__}"
        )
    return data


def check_training_data(data: object, where: str) -> Dataset:
    """Return `data` if it is a `Dataset` with claim counts, otherwise raise.

    The first check of every ``fit`` (spec §14.10.2): the type of the dataset,
    then its claim counts, before any other check.

    Parameters
    ----------
    data : object
        The argument of ``fit``.
    where : str
        ``"<Model>.fit"``, for the error messages.

    Raises
    ------
    TypeError
        If `data` is not a `Dataset`.
    ValueError
        If the dataset has no claim counts (an unlabelled part).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench import Dataset
    >>> from insbench.baselines._base import check_training_data
    >>> part = Dataset(np.array([1, 2]), pd.DataFrame({"a": [1, 2]}), np.ones(2), None)
    >>> check_training_data(part, "PoissonGLM.fit")
    Traceback (most recent call last):
    ...
    ValueError: PoissonGLM.fit needs claim counts; this dataset has none (an unlabelled part)
    """
    dataset = check_dataset(data, where)
    if dataset.claim_count is None:
        raise unlabelled_error(where)
    return dataset


def capped_exposure(exposure: npt.ArrayLike) -> FloatArray:
    """Return ``min(exposure, 1)``, the exposure every baseline reads (spec §13.9, rule 5).

    A new float64 array. Where every exposure is at most 1 (clean data, and
    every task without exposure artefacts) its values are those of
    `exposure`, bit for bit.

    Parameters
    ----------
    exposure : array_like
        Recorded exposures in years, positive.

    Returns
    -------
    numpy.ndarray
        float64 of the same shape.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.baselines._base import capped_exposure
    >>> capped_exposure(np.array([0.25, 1.0, 1.1506849315068493]))
    array([0.25, 1.  , 1.  ])
    """
    return np.asarray(
        np.minimum(np.asarray(exposure, dtype=np.float64), EXPOSURE_CAP), dtype=np.float64
    )


def training_arrays(data: Dataset, model: str) -> tuple[FloatArray, FloatArray]:
    """Return the claim counts (as float64) and the capped exposure of a training dataset.

    The exposure is `capped_exposure` of ``data.exposure``, ``min(e, 1)``
    (spec §13.9, rule 5): equal to ``data.exposure`` on data without
    exposure artefacts.

    Raises
    ------
    ValueError
        If the dataset has no claim counts (an unlabelled part), no policies
        or no claims: the frequency is then not estimable (the Poisson
        likelihood grows as the rate falls to 0, so its maximum-likelihood
        estimate does not exist).
    """
    counts = claim_counts(data, f"{model}.fit").astype(np.float64)
    if len(data) == 0:
        raise ValueError(f"{model}.fit needs at least one policy, but the dataset is empty")
    if not counts.any():
        raise ValueError(
            f"{model}.fit needs at least one claim, but the {len(data):,} policies of the "
            "dataset have none: the Poisson maximum-likelihood estimate of a claim "
            "frequency does not exist"
        )
    return counts, capped_exposure(data.exposure)


def check_column_names(X: pd.DataFrame, model: str) -> None:  # noqa: N803
    """Require string column names, which the models use to name their terms."""
    bad = [name for name in X.columns if not isinstance(name, str)]
    if bad:
        raise TypeError(
            f"{model} needs string column names in X, got {bad[0]!r} ({type(bad[0]).__name__})"
        )


def extra_numeric_columns(X: pd.DataFrame) -> tuple[str, ...]:  # noqa: N803
    """Return the numeric columns of `X` that are not part of the feature schema.

    These are the noise features ``aux_*`` (and any numeric column a user
    added). Boolean, integer and floating columns count as numeric; the order
    is that of `X`. The schema includes the high-cardinality columns
    ``vehicle_model`` and ``postcode``
    (`insbench.portfolio.HIGH_CARDINALITY_FEATURES`), which are categorical
    and never extra numeric columns, whatever their dtype (spec §12.10).
    """
    types = pd.api.types
    return tuple(
        name
        for name, dtype in X.dtypes.items()
        if name not in FEATURES
        and name not in HIGH_CARDINALITY_FEATURES
        and (
            types.is_bool_dtype(dtype)
            or types.is_integer_dtype(dtype)
            or types.is_float_dtype(dtype)
        )
    )


def require_columns(X: pd.DataFrame, names: tuple[str, ...], model: str) -> None:  # noqa: N803
    """Raise a ``ValueError`` if `X` lacks a column the model uses."""
    missing = [name for name in names if name not in X.columns]
    if missing:
        raise ValueError(
            f"X lacks the columns {missing} that {model} uses; "
            "predict needs the same feature columns as fit"
        )


def numeric_values(
    X: pd.DataFrame,  # noqa: N803
    name: str,
    model: str,
    *,
    missing: bool = False,
) -> FloatArray:
    """Return a numeric column as a float64 array, rejecting infinite (and missing) values.

    Parameters
    ----------
    X : pandas.DataFrame
        The features.
    name : str
        The column.
    model : str
        Name of the model, for messages.
    missing : bool, default False
        Whether a missing value is accepted; it is returned as NaN. The
        defect rules of spec §13.9 read the columns they impute this way
        (`insbench.baselines._defects`). Infinite values raise either way.

    Raises
    ------
    ValueError
        If a value is infinite, or missing while `missing` is false.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench.baselines._base import numeric_values
    >>> X = pd.DataFrame({"aux_01": [0.5, np.nan, -1.0]})
    >>> numeric_values(X, "aux_01", "PoissonGLM", missing=True)
    array([ 0.5,  nan, -1. ])
    >>> numeric_values(X, "aux_01", "PoissonGLM")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: column 'aux_01' of X has 1 missing or infinite values (first at row 1); ...
    """
    values = np.asarray(X[name].to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
    bad = np.isinf(values) if missing else ~np.isfinite(values)
    if bad.any():
        what = "infinite" if missing else "missing or infinite"
        need = "finite numbers or missing values" if missing else "finite numbers"
        raise ValueError(
            f"column {name!r} of X has {int(np.count_nonzero(bad)):,} {what} "
            f"values (first at row {int(np.argmax(bad))}); {model} needs {need}"
        )
    return values


def quiet_matmul(a: FloatArray, b: FloatArray) -> FloatArray:
    """Return ``a @ b`` without the spurious floating-point warnings of Accelerate (D-194).

    The Accelerate builds of numpy 2.1 and 2.2 on macOS set the flags
    "divide by zero", "overflow" and "invalid value" in ``matmul`` on finite
    input (numpy 2.3 and later do not). A product divides nothing, and a real
    overflow or invalid operation leaves an infinity or a NaN in the result,
    since a non-finite partial sum never becomes finite again. So the product
    is computed with the three flags ignored and, only when the result is not
    finite, computed again under the caller's error state, which then warns
    exactly as a plain ``a @ b`` does. The value is that of ``a @ b`` bit for
    bit.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.baselines._base import quiet_matmul
    >>> quiet_matmul(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([1.0, -1.0]))
    array([-1., -1.])
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        product = np.asarray(a @ b, dtype=np.float64)
    if not np.isfinite(product).all():
        product = np.asarray(a @ b, dtype=np.float64)  # warns as a plain product would
    return product


def rate_from_log(log_rate: FloatArray) -> FloatArray:
    """Return ``exp(log_rate)``, kept finite and strictly positive.

    The argument is clipped to ``[-700, 700]`` before the exponential, which
    only matters for absurd extrapolations: without it such a prediction would
    be 0 or infinite, and neither is a valid frequency.
    """
    return np.asarray(np.exp(np.clip(log_rate, -_MAX_LOG_RATE, _MAX_LOG_RATE)), dtype=np.float64)
