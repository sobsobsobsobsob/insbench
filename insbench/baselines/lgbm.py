"""Gradient-boosted trees (LightGBM): the Poisson frequency and the Tweedie pure premium.

`LightGBMPoisson` and `LightGBMTweedie` share the encoding of the features,
the hyperparameters (`DEFAULT_PARAMS`, D-044; public as
``LightGBMPoisson().hyperparameters``) and the training loop; they differ in
the objective, the label, the weights and the initial score.

Data defects (spec §13.9, D-127, D-141): LightGBM handles missing values
natively, so the models neither impute nor add indicators. A value of a
numeric feature outside its logical range is made missing (rule 1 of
`insbench.baselines._defects`), a missing category becomes NaN
(`_codes_or_nan`), and the exposure is read capped at 1 (rule 5). On data
without defects the encoded matrix, the labels, the weights and the initial
scores are those of v0.3, bit for bit.
"""

import difflib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Final, Self

import numpy as np
import pandas as pd

from insbench.baselines._base import (
    FloatArray,
    capped_exposure,
    check_column_names,
    check_dataset,
    check_training_data,
    claim_totals,
    not_fitted,
    optional_import,
    rate_from_log,
    require_columns,
    training_arrays,
)
from insbench.baselines._defects import category_codes_or_missing, observed_numeric
from insbench.portfolio import (
    CATEGORIES,
    FEATURE_RANGE,
    HIGH_CARDINALITY_FEATURES,
    ORDERED_FEATURES,
)
from insbench.task import Dataset, claim_counts

__all__ = ["DEFAULT_PARAMS", "TWEEDIE_VARIANCE_POWER", "LightGBMPoisson", "LightGBMTweedie"]

DEFAULT_PARAMS: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "num_boost_round": 400,
        "learning_rate": 0.05,
        "num_leaves": 16,
        "min_data_in_leaf": 200,
        "min_sum_hessian_in_leaf": 5.0,
        "lambda_l2": 1.0,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "max_bin": 255,
        "cat_smooth": 10.0,
        "cat_l2": 10.0,
        "min_data_per_group": 100,
        "seed": 0,
        "num_threads": 1,
    }
)
"""Hyperparameters of `LightGBMPoisson` and `LightGBMTweedie`, the one place where they are set."""

TWEEDIE_VARIANCE_POWER: Final = 1.5
"""The variance power of `LightGBMTweedie` (spec §10.8), also the default power of the metric."""

_FIXED_PARAMS: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "objective": "poisson",
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
)

_TWEEDIE_PARAMS: Final[Mapping[str, Any]] = MappingProxyType(
    {
        **_FIXED_PARAMS,
        "objective": "tweedie",
        "tweedie_variance_power": TWEEDIE_VARIANCE_POWER,
    }
)


# name -> (integer?, lower bound, lower bound included?, upper bound or None)
_PARAM_RANGE: Final[Mapping[str, tuple[bool, float, bool, float | None]]] = MappingProxyType(
    {
        "num_boost_round": (True, 1, True, None),
        "learning_rate": (False, 0.0, False, None),
        "num_leaves": (True, 2, True, 131072),
        "min_data_in_leaf": (True, 0, True, None),
        "min_sum_hessian_in_leaf": (False, 0.0, True, None),
        "lambda_l2": (False, 0.0, True, None),
        "feature_fraction": (False, 0.0, False, 1.0),
        "bagging_fraction": (False, 0.0, False, 1.0),
        "bagging_freq": (True, 0, True, None),
        "max_bin": (True, 2, True, None),
        "cat_smooth": (False, 0.0, True, None),
        "cat_l2": (False, 0.0, True, None),
        "min_data_per_group": (True, 1, True, None),
        "seed": (True, 0, True, 2**31 - 1),
        "num_threads": (True, 1, True, None),
    }
)


def _check_param(name: str, value: object) -> int | float:
    """Return a hyperparameter as a plain ``int`` or ``float``, or raise."""
    integer, lower, closed, upper = _PARAM_RANGE[name]
    if isinstance(value, bool | np.bool_):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if integer:
        if isinstance(value, float | np.floating) and float(value).is_integer():
            value = int(value)
        if not isinstance(value, int | np.integer):
            raise TypeError(f"{name} must be an integer, got {value!r}")
        number: int | float = int(value)
    elif isinstance(value, int | float | np.integer | np.floating):
        number = float(value)
    else:
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    inside = math.isfinite(number) and (number >= lower if closed else number > lower)
    if not inside or (upper is not None and number > upper):
        left = "[" if closed else "("
        right = f"{upper}]" if upper is not None else "inf)"
        raise ValueError(f"{name} must be in {left}{lower}, {right}, got {value!r}")
    return number


@dataclass(frozen=True)
class _Column:
    name: str
    kind: str  # "numeric", "ordinal", "categorical" or "code"
    categories: tuple[Any, ...] | None


def _codes_or_nan(name: str, values: Any) -> FloatArray:
    """Return the codes of a schema categorical as float64, NaN for a missing value.

    The code of a value is its position in ``CATEGORIES[name]``
    (`insbench.baselines._defects.category_codes_or_missing`, which reads
    `insbench.portfolio.category_codes` on values without missing cells); a
    missing value (NaN, None, a missing category) is NaN, which LightGBM
    treats as its missing value (spec §13.9). A label outside the list
    raises ``ValueError``, as in v0.3 (rule 6). Without missing values the
    numbers are those of ``category_codes(name, values)``.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.baselines.lgbm import _codes_or_nan
    >>> _codes_or_nan("area", pd.Categorical(["F", None, "A"]))
    array([ 5., nan,  0.])
    >>> _codes_or_nan("fuel", ["diesel", "gas"])  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: 'fuel' has a value outside its category list: 'gas'; ...
    """
    codes = category_codes_or_missing(name, values)
    out = np.asarray(codes, dtype=np.float64)
    out[codes < 0] = np.nan
    return out


def _sorted_labels(series: pd.Series) -> tuple[str, ...]:
    """Return the distinct labels of a string or object column, as strings, sorted."""
    return tuple(sorted({str(value) for value in series.dropna().unique()}))


def _label_positions(series: pd.Series, categories: tuple[Any, ...]) -> FloatArray:
    """Return the position of each value in `categories`; NaN if missing or unknown.

    A categorical is matched by its labels, any other column by its values as
    strings (the encoder's v0.2 rule).
    """
    values = series.astype(object)
    if not isinstance(series.dtype, pd.CategoricalDtype):
        values = values.where(series.isna(), series.astype(str))
    codes = pd.Index(list(categories), dtype=object).get_indexer(values)
    return np.where(codes < 0, np.nan, codes)


def _high_cardinality_codes(series: pd.Series, categories: tuple[Any, ...]) -> FloatArray:
    """Return the integer codes of an hc column (D-101): positions in its category list.

    A categorical with exactly the fitted categories is read through its
    codes; anything else by its labels (`_label_positions`), which gives the
    same numbers.
    """
    data = series.array
    if isinstance(data, pd.Categorical) and tuple(data.categories) == categories:
        codes = np.asarray(data.codes, dtype=np.float64)
        codes[codes < 0] = np.nan
        return codes
    return _label_positions(series, categories)


class _Encoder:
    """Turns the features into the float64 matrix LightGBM is trained on.

    The hc columns ``vehicle_model`` and ``postcode`` (and only these) become
    integer codes, numeric for LightGBM (spec §12.10, D-101): a categorical
    by its category list, a string or object column by its sorted distinct
    training labels. Their category lists are brand-major and region-major,
    so contiguous code ranges are brands and regions.

    Defects (spec §13.9): a value of one of the six numeric features outside
    its `insbench.portfolio.FEATURE_RANGE` (+-inf included) is NaN, like a
    missing value (rule 1); the schema categoricals ``vehicle_brand``,
    ``fuel``, ``region`` and ``area`` are coded by `_codes_or_nan`, NaN when
    missing; an hc column is NaN when missing (v0.3). Every other numeric
    column enters as it is, NaN and +-inf included, as in v0.3.
    """

    def __init__(self, X: pd.DataFrame, model: str = "LightGBMPoisson") -> None:  # noqa: N803
        self.model = model
        types = pd.api.types
        columns = []
        for name, dtype in X.dtypes.items():
            if name in CATEGORIES:
                kind = "ordinal" if name in ORDERED_FEATURES else "categorical"
                columns.append(_Column(name, kind, None))
            elif name in HIGH_CARDINALITY_FEATURES and isinstance(dtype, pd.CategoricalDtype):
                columns.append(_Column(name, "code", tuple(dtype.categories)))
            elif name in HIGH_CARDINALITY_FEATURES and (
                types.is_string_dtype(dtype) or types.is_object_dtype(dtype)
            ):
                columns.append(_Column(name, "code", _sorted_labels(X[name])))
            elif isinstance(dtype, pd.CategoricalDtype):
                kind = "ordinal" if dtype.ordered else "categorical"
                columns.append(_Column(name, kind, tuple(dtype.categories)))
            elif (
                types.is_bool_dtype(dtype)
                or types.is_integer_dtype(dtype)
                or types.is_float_dtype(dtype)
            ):
                columns.append(_Column(name, "numeric", None))
            elif types.is_string_dtype(dtype) or types.is_object_dtype(dtype):
                columns.append(_Column(name, "categorical", _sorted_labels(X[name])))
            else:
                raise TypeError(f"column {name!r} of X has dtype {dtype}, which {model} cannot use")
        self.columns = tuple(columns)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    @property
    def categorical(self) -> list[int]:
        return [i for i, column in enumerate(self.columns) if column.kind == "categorical"]

    def matrix(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        require_columns(X, self.names, self.model)
        matrix = np.empty((len(X), len(self.columns)), dtype=np.float64)
        for index, column in enumerate(self.columns):
            series = X[column.name]
            if column.kind == "numeric" and column.name in FEATURE_RANGE:
                matrix[:, index] = observed_numeric(X, column.name, self.model)  # rule 1
            elif column.kind == "numeric":
                matrix[:, index] = series.to_numpy(dtype=np.float64, na_value=np.nan)
            elif column.categories is None:
                matrix[:, index] = _codes_or_nan(column.name, series)
            elif column.kind == "code":
                matrix[:, index] = _high_cardinality_codes(series, column.categories)
            else:
                matrix[:, index] = _label_positions(series, column.categories)
        return matrix


class _LightGBMModel:
    """The parts `LightGBMPoisson` and `LightGBMTweedie` share.

    A subclass sets `_fixed` (objective and the parameters that cannot be
    changed) and implements ``fit`` with `_train`.
    """

    _fixed: ClassVar[Mapping[str, Any]]

    def __init__(self, **hyperparameters: Any) -> None:
        name = type(self).__name__
        unknown = [key for key in hyperparameters if key not in DEFAULT_PARAMS]
        if unknown:
            close = difflib.get_close_matches(unknown[0], list(DEFAULT_PARAMS), n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            raise ValueError(
                f"unknown hyperparameter {unknown[0]!r}{hint}; "
                f"{name} accepts: {', '.join(DEFAULT_PARAMS)}"
            )
        checked = {key: _check_param(key, value) for key, value in hyperparameters.items()}
        optional_import("lightgbm", name)
        self._hyperparameters: dict[str, Any] = {**DEFAULT_PARAMS, **checked}
        self._encoder: _Encoder | None = None
        self._booster: Any = None
        self._log_base_rate = 0.0

    def __repr__(self) -> str:
        changed = {k: v for k, v in self._hyperparameters.items() if v != DEFAULT_PARAMS[k]}
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in changed.items())})"

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """The hyperparameters in use: the defaults with the overrides, a new ``dict``.

        Changing the returned ``dict`` does not change the model.

        Examples
        --------
        >>> from insbench.baselines import LightGBMTweedie
        >>> model = LightGBMTweedie(num_leaves=15)
        >>> model.hyperparameters["num_leaves"], model.hyperparameters["num_boost_round"]
        (15, 400)
        """
        return dict(self._hyperparameters)

    def _train(
        self,
        dataset: Dataset,
        *,
        label: FloatArray,
        weight: FloatArray | None,
        init_score: FloatArray,
        log_base_rate: float,
    ) -> None:
        """Train the booster on the encoded features of `dataset` and keep it."""
        name = type(self).__name__
        lightgbm = optional_import("lightgbm", name)
        check_column_names(dataset.X, name)
        encoder = _Encoder(dataset.X, name)
        params = {**self._hyperparameters, **self._fixed}
        rounds = int(params.pop("num_boost_round"))
        train_set = lightgbm.Dataset(
            encoder.matrix(dataset.X),
            label=label,
            weight=weight,
            init_score=init_score,
            feature_name=list(encoder.names),
            categorical_feature=encoder.categorical,
            params=params,
            free_raw_data=True,
        )
        booster = lightgbm.train(params, train_set, num_boost_round=rounds)
        self._encoder, self._booster, self._log_base_rate = encoder, booster, log_base_rate

    def _predict(self, data: Dataset) -> FloatArray:
        encoder, booster = self._fitted()
        dataset = check_dataset(data, f"{type(self).__name__}.predict")
        raw = booster.predict(
            encoder.matrix(dataset.X),
            raw_score=True,
            num_threads=self._hyperparameters["num_threads"],
        )
        return rate_from_log(np.asarray(raw, dtype=np.float64) + self._log_base_rate)

    def _fitted(self) -> tuple[_Encoder, Any]:
        if self._encoder is None or self._booster is None:
            raise not_fitted(type(self).__name__)
        return self._encoder, self._booster

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Columns of ``X`` the model was fitted with, in the order of the booster."""
        return self._fitted()[0].names


class LightGBMPoisson(_LightGBMModel):
    """Gradient-boosted trees with the Poisson objective (LightGBM).

    The model is ``claim_count ~ Poisson(exposure * exp(F(x)))`` with ``F`` a
    sum of regression trees. The exposure enters as an offset: the booster
    starts from ``init_score = log(e) + log(sum(N) / sum(e))``, with ``e =
    min(exposure, 1)``, and the trees learn the deviation of the log frequency
    from the overall one. `predict` returns annual frequencies and does not
    use the exposure.

    All columns of ``X`` are used. ``vehicle_brand``, ``fuel`` and ``region``
    (and any other unordered categorical or string column) are LightGBM
    categorical features; ``area`` (and any other ordered categorical) enters
    by its rank; numeric columns enter as they are, and missing numeric values
    are left to LightGBM.

    The high-cardinality columns ``vehicle_model`` and ``postcode``, and only
    these, enter as integer codes, as numeric features (spec §12.10, D-101):
    the position of the value in the column's category list, or for a string
    column in its sorted distinct training labels; a missing value, or one
    not seen when fitting, is NaN. Their category lists are brand-major and
    region-major, so a range of codes is a group of brands or regions.
    LightGBM's documentation advises treating a high-cardinality categorical
    as numeric, and native categoricals with these hyperparameters overfit
    badly at such cardinalities.

    **Data defects** (spec §13.9, D-127). LightGBM handles missing values
    natively, so nothing is imputed and no indicator is added. A value of a
    numeric feature outside its logical range (such as a sentinel age of 99;
    the ranges are listed at `PoissonGLM`) is treated as missing; a missing
    ``vehicle_brand``, ``fuel``, ``region`` or ``area`` is passed as
    LightGBM's missing value, while a label outside its category list still
    raises ``ValueError``. A recorded exposure above 1 is read as 1 (the cap
    ``e = min(exposure, 1)`` above). These rules act only on cells and rows
    with a defect and never warn, so on data without defects they change
    nothing.

    The hyperparameters are fixed (D-044): the defaults, which
    ``LightGBMPoisson().hyperparameters`` lists, are set in one place and are
    not tuned to a task. The objective, ``deterministic=True`` and
    ``force_row_wise=True`` cannot be changed. With the default single
    thread and seed, two fits on the same data give identical predictions.

    Needs the ``baselines`` extra (lightgbm).

    Parameters
    ----------
    **hyperparameters
        Overrides of the defaults, by keyword: ``num_boost_round`` (400),
        ``learning_rate`` (0.05), ``num_leaves`` (16), ``min_data_in_leaf``
        (200), ``min_sum_hessian_in_leaf`` (5.0), ``lambda_l2`` (1.0),
        ``feature_fraction`` (0.8), ``bagging_fraction`` (0.8),
        ``bagging_freq`` (1), ``max_bin`` (255), ``cat_smooth`` (10.0),
        ``cat_l2`` (10.0), ``min_data_per_group`` (100), ``seed`` (0) and
        ``num_threads`` (1). They have the meaning LightGBM gives them.

    Attributes
    ----------
    hyperparameters : dict
        The hyperparameters in use: the defaults with the overrides (a
        read-only property that returns a new ``dict``).

    Raises
    ------
    ImportError
        If lightgbm is not installed.
    TypeError
        If a hyperparameter is not a number of the expected kind.
    ValueError
        If a hyperparameter is unknown or outside its range.

    Examples
    --------
    At level 1 the truth has smooth effects that are not linear. The trees
    find them without being told, the linear GLM cannot follow:

    >>> from insbench import make_task
    >>> from insbench.baselines import LightGBMPoisson, PoissonGLM
    >>> task = make_task(1, n_policies=20_000)
    >>> train, test = task.split()
    >>> model = LightGBMPoisson(num_boost_round=100).fit(train)
    >>> model
    LightGBMPoisson(num_boost_round=100)
    >>> trees = task.evaluate(model.predict(test), on=test).score
    >>> glm = task.evaluate(PoissonGLM().fit(train).predict(test), on=test).score
    >>> bool(trees > glm)
    True

    Only the number of trees was changed; the other hyperparameters keep
    their defaults:

    >>> model.hyperparameters["num_boost_round"], model.hyperparameters["learning_rate"]
    (100, 0.05)
    >>> model.feature_names[:3]
    ('driver_age', 'licence_years', 'bonus_malus')
    """

    _fixed = _FIXED_PARAMS

    def fit(self, data: Dataset) -> Self:
        """Train the booster.

        Parameters
        ----------
        data : Dataset
            Training data. The exposure enters through the initial score
            ``log(min(exposure, 1))``.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`, or a column of ``X`` has a name that
            is not a string or a dtype that cannot be used (dates, for
            example).
        ValueError
            If the dataset has no claim counts (an unlabelled part), is empty
            or has no claims, or if a schema feature has a value outside its
            category list.

        Examples
        --------
        The fit draws random subsets of the policies and features, from a
        fixed seed, so it can be repeated exactly:

        >>> from insbench import make_task
        >>> from insbench.baselines import LightGBMPoisson
        >>> task = make_task(0, n_policies=5_000)
        >>> train, test = task.split()
        >>> first = LightGBMPoisson(num_boost_round=50).fit(train).predict(test)
        >>> second = LightGBMPoisson(num_boost_round=50).fit(train).predict(test)
        >>> bool((first == second).all())
        True
        """
        optional_import("lightgbm", "LightGBMPoisson")
        dataset = check_training_data(data, "LightGBMPoisson.fit")
        counts, exposure = training_arrays(dataset, "LightGBMPoisson")  # capped at 1 (rule 5)
        log_base_rate = math.log(float(counts.sum() / exposure.sum()))
        self._train(
            dataset,
            label=counts,
            weight=None,
            init_score=np.log(exposure) + log_base_rate,
            log_base_rate=log_base_rate,
        )
        return self

    def predict(self, data: Dataset) -> FloatArray:
        """Predict the annual claim frequency of every policy.

        Parameters
        ----------
        data : Dataset
            Policies to predict for. Only ``data.X`` is read: the prediction is
            a rate per unit of exposure and does not depend on the exposure or
            the claim counts of `data`. A categorical value that was not seen
            when fitting is treated as missing, as are a missing value and a
            value of a numeric feature outside its logical range (the defect
            rules of the class docstring).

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
            If `data` is not a `Dataset`.
        ValueError
            If ``data.X`` lacks a column the model was fitted with, or a schema
            feature has a value outside its category list.

        Examples
        --------
        The prediction is a rate per year. Multiply it by the exposure to get
        the expected number of claims of a policy:

        >>> from insbench import make_task
        >>> from insbench.baselines import LightGBMPoisson
        >>> task = make_task(0, n_policies=5_000)
        >>> train, test = task.split()
        >>> frequency = LightGBMPoisson(num_boost_round=50).fit(train).predict(test)
        >>> frequency.shape, bool((frequency > 0).all())
        ((1000,), True)
        >>> expected_claims = frequency * test.exposure
        >>> bool((expected_claims <= frequency).all())  # no policy runs longer than a year
        True
        """
        return self._predict(data)

    @property
    def booster(self) -> Any:
        """The fitted ``lightgbm.Booster``, e.g. for feature importances.

        Its raw score is the log frequency relative to the overall frequency of
        the training data; `predict` adds that constant back.
        """
        return self._fitted()[1]


class LightGBMTweedie(_LightGBMModel):
    """Gradient-boosted trees with the Tweedie objective for the pure premium (LightGBM).

    The model fits the claim amount per year of exposure, ``S / exposure``
    (``S`` the total amount of the claims of a policy, 0 without claims), with
    exposure weights and the Tweedie objective of variance power 1.5 (log link,
    spec §10.8): a compound Poisson-gamma likelihood, which has a point mass at
    0 and a continuous part for the policies with claims. The booster starts
    from the overall pure premium of the training data,
    ``sum(S) / sum(exposure)``, and the trees learn the deviation of the log
    pure premium from it. `predict` returns the pure premium per year (expected
    total claim amount per year of exposure) and does not use the exposure.

    The amounts are measured in the unit ``c = severity / frequency =
    sum(S) sum(exposure) / sum(N)**2`` of the training data: the label is
    ``S / (exposure c)``, the initial score ``2 log(sum(N) / sum(exposure))``
    (the overall pure premium in this unit is the squared frequency), and
    predictions are converted back. There are two reasons for this unit
    (spec §10.8, D-080):

    * The model does not depend on the currency, as a benchmark model with
      fixed hyperparameters must not. The Tweedie gradients and hessians of
      amounts multiplied by ``k`` are ``k**0.5`` times larger, while
      ``min_sum_hessian_in_leaf`` and ``lambda_l2`` are absolute, so in a
      fixed unit the unit of money would act as an untuned regularisation
      knob. In unit ``c``, amounts multiplied by ``k`` give the same trees
      and ``k`` times the predictions.
    * In unit ``c`` the expected hessian of a policy at the start is its
      expected number of claims, ``exposure * sum(N) / sum(exposure)``. This
      is the scale on which the hyperparameters shared with `LightGBMPoisson`
      were set (D-044) up to a factor of about 2: LightGBM's Poisson hessian
      is the expected number of claims times its constant
      ``exp(poisson_max_delta_step) = exp(0.7)``, about 2.01, so here
      ``min_sum_hessian_in_leaf`` and ``lambda_l2`` weigh about twice as
      much against the hessians. At power 1.5 LightGBM's Tweedie hessian is
      ``exposure (0.5 y p**-0.5 + 0.5 p**0.5)``, with ``y`` the label and
      ``p`` the current prediction, both in unit ``c``; at the start ``p`` is
      the squared frequency, and with ``E[y] = p`` the hessian has the
      expectation ``exposure p**0.5``. Unlike the Poisson hessian it depends
      on the label, so for a policy without claims it is half the expected
      value.

    The features, their encoding and the hyperparameters are those of
    `LightGBMPoisson` (``LightGBMPoisson().hyperparameters``, fixed and not
    tuned to a task, D-044); the objective, the variance power,
    ``deterministic=True`` and ``force_row_wise=True`` cannot be changed. With
    the default single thread and seed, two fits on the same data give
    identical predictions.

    **Data defects** (spec §13.9, D-127): as in `LightGBMPoisson`, missing
    values and values of a numeric feature outside its logical range are
    passed to LightGBM as missing, and a label outside its category list
    raises. Wherever the exposure is read above (the label, the weight, the
    unit ``c`` and the initial score), it is ``min(exposure, 1)``: a
    recorded exposure above 1 is read as 1. On data without defects these
    rules change nothing.

    Needs the ``baselines`` extra (lightgbm).

    Parameters
    ----------
    **hyperparameters
        Overrides of the defaults, by keyword, as for `LightGBMPoisson`.

    Attributes
    ----------
    hyperparameters : dict
        The hyperparameters in use: the defaults with the overrides (a
        read-only property that returns a new ``dict``).

    Raises
    ------
    ImportError
        If lightgbm is not installed.
    TypeError
        If a hyperparameter is not a number of the expected kind.
    ValueError
        If a hyperparameter is unknown or outside its range.

    See Also
    --------
    LightGBMPoisson : The claim frequency with the same trees.

    Notes
    -----
    The weighted Tweedie deviance of ``S / exposure`` with weight
    ``exposure`` is the loss whose expected excess `insbench.Task.evaluate_pure_premium`
    reports at its default power (spec §10.7), so the booster minimises the
    observed counterpart of the metric it is scored by.

    With the fixed hyperparameters the booster fits the noise of the
    amounts on small portfolios, and its Score falls to about 0, the Score
    of `Null`, or far below. With the defaults of
    ``benchmarks/learning_curves.py`` on the tuning worlds ``dgp_seed`` 0-4
    (``seed = dgp_seed``), the median Score at 10,000 policies was -5.25,
    -3.12 and -10.05 at levels 0, 1 and 2. At level 2 on ``dgp_seed`` 0-9
    the median was -2.39 at 25,000 policies and -0.30 at 50,000 policies
    (-0.67 to +0.05). So the Score is far below 0 at 10,000 to 25,000
    policies, and around 0 at 50,000 policies at level 2. Learning curves of
    this model at small sizes describe these hyperparameters, not a property
    of the data.

    Examples
    --------
    >>> from insbench import make_task
    >>> from insbench.baselines import LightGBMTweedie
    >>> task = make_task(1, n_policies=20_000, dgp_seed=7, seed=42)
    >>> train, test = task.split()
    >>> model = LightGBMTweedie(num_boost_round=100).fit(train)
    >>> model
    LightGBMTweedie(num_boost_round=100)
    >>> model.feature_names == tuple(train.X.columns)  # every column is used
    True
    >>> prediction = model.predict(test)  # expected claim amount per year
    >>> prediction.shape == (len(test),), bool((prediction > 0).all())
    (True, True)
    >>> report = task.evaluate_pure_premium(prediction, on=test)
    >>> report.target, report.power
    ('pure_premium', 1.5)
    """

    _fixed = _TWEEDIE_PARAMS

    def fit(self, data: Dataset) -> Self:
        """Train the booster on the claim amounts per year of exposure.

        Parameters
        ----------
        data : Dataset
            Training data with its claims (``data.claims``), as returned by
            `insbench.Task.split`. The label of a policy is the total amount
            of its claims divided by its exposure (in the unit severity /
            frequency of `data`, see the class docstring), its weight the
            exposure; the exposure is capped at 1 throughout.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        TypeError
            If `data` is not a `Dataset`, or a column of ``X`` has a name that
            is not a string or a dtype that cannot be used (dates, for
            example).
        ValueError
            If the dataset has no claim counts (an unlabelled part), is
            empty, carries no claims table (``claims=None``) or has no
            claims, or if a schema feature has a value outside its category
            list.

        Examples
        --------
        The fit does not depend on the currency. With the amounts in a unit
        worth a quarter of the old one, every prediction is 4 times larger:

        >>> import numpy as np
        >>> from insbench import Dataset, make_task
        >>> from insbench.baselines import LightGBMTweedie
        >>> task = make_task(0, n_policies=5_000)
        >>> train, test = task.split()
        >>> converted = Dataset(
        ...     policy_id=train.policy_id,
        ...     X=train.X,
        ...     exposure=train.exposure,
        ...     claim_count=train.claim_count,
        ...     claims=train.claims.assign(amount=4.0 * train.claims["amount"]),
        ... )
        >>> old = LightGBMTweedie(num_boost_round=50).fit(train).predict(test)
        >>> new = LightGBMTweedie(num_boost_round=50).fit(converted).predict(test)
        >>> bool(np.allclose(new, 4.0 * old))
        True
        """
        name = type(self).__name__
        optional_import("lightgbm", name)
        dataset = check_training_data(data, f"{name}.fit")
        if len(dataset) == 0:
            raise ValueError(f"{name}.fit needs at least one policy, but the dataset is empty")
        totals = claim_totals(dataset, name)
        if not totals.any():
            raise ValueError(
                f"{name}.fit needs at least one claim, but the {len(dataset):,} policies of the "
                "dataset have none: the overall pure premium, where the booster starts, would "
                "be 0"
            )
        exposure = capped_exposure(dataset.exposure)  # min(e, 1), rule 5 of spec §13.9
        total, years = float(totals.sum()), float(exposure.sum())
        claims = float(np.sum(claim_counts(dataset, f"{name}.fit"), dtype=np.float64))
        unit = total * years / claims**2  # severity / frequency: see the class docstring
        self._train(
            dataset,
            label=totals / (exposure * unit),
            weight=exposure,
            # The overall pure premium in this unit, total / years / unit, is frequency**2;
            # the raw score of the trees is the log pure premium relative to it.
            init_score=np.full(len(dataset), 2.0 * math.log(claims / years)),
            log_base_rate=math.log(total / years),
        )
        return self

    def predict(self, data: Dataset) -> FloatArray:
        """Predict the pure premium per year of every policy.

        Parameters
        ----------
        data : Dataset
            Policies to predict for. Only ``data.X`` is read: the prediction
            is the expected claim amount per year of exposure and does not
            depend on the exposure, the claim counts or the claims of `data`.
            A categorical value that was not seen when fitting is treated as
            missing, as are a missing value and a value of a numeric feature
            outside its logical range (the defect rules of the class
            docstring).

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
            If `data` is not a `Dataset`.
        ValueError
            If ``data.X`` lacks a column the model was fitted with, or a schema
            feature has a value outside its category list.

        Examples
        --------
        The prediction is an amount per year. The risk premium of a policy is
        the prediction times its exposure:

        >>> from insbench import make_task
        >>> from insbench.baselines import LightGBMTweedie
        >>> task = make_task(0, n_policies=5_000)
        >>> train, test = task.split()
        >>> pure_premium = LightGBMTweedie(num_boost_round=50).fit(train).predict(test)
        >>> pure_premium.shape, bool((pure_premium > 0).all())
        ((1000,), True)
        >>> risk_premium = pure_premium * test.exposure
        >>> bool((risk_premium <= pure_premium).all())  # no policy runs longer than a year
        True
        """
        return self._predict(data)

    @property
    def booster(self) -> Any:
        """The fitted ``lightgbm.Booster``, e.g. for feature importances.

        Its raw score is the log pure premium relative to the overall pure
        premium of the training data; `predict` adds that constant back.
        """
        return self._fitted()[1]
