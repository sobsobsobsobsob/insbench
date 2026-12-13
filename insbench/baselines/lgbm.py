"""Gradient-boosted trees with a Poisson objective (LightGBM)."""

import difflib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Self

import numpy as np
import pandas as pd

from insbench.baselines._base import (
    FloatArray,
    check_column_names,
    check_dataset,
    not_fitted,
    optional_import,
    rate_from_log,
    require_columns,
    training_arrays,
)
from insbench.portfolio import CATEGORIES, ORDERED_FEATURES, category_codes
from insbench.task import Dataset

__all__ = ["DEFAULT_PARAMS", "LightGBMPoisson"]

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
"""Hyperparameters of `LightGBMPoisson`, the single place where they are set."""

_FIXED_PARAMS: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "objective": "poisson",
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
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
    kind: str  # "numeric", "ordinal" or "categorical"
    categories: tuple[Any, ...] | None


class _Encoder:
    """Turns the features into the float64 matrix LightGBM is trained on."""

    def __init__(self, X: pd.DataFrame) -> None:  # noqa: N803
        types = pd.api.types
        columns = []
        for name, dtype in X.dtypes.items():
            if name in CATEGORIES:
                kind = "ordinal" if name in ORDERED_FEATURES else "categorical"
                columns.append(_Column(name, kind, None))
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
                labels = sorted({str(value) for value in X[name].dropna().unique()})
                columns.append(_Column(name, "categorical", tuple(labels)))
            else:
                raise TypeError(
                    f"column {name!r} of X has dtype {dtype}, which LightGBMPoisson cannot use"
                )
        self.columns = tuple(columns)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    @property
    def categorical(self) -> list[int]:
        return [i for i, column in enumerate(self.columns) if column.kind == "categorical"]

    def matrix(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        require_columns(X, self.names, "LightGBMPoisson")
        matrix = np.empty((len(X), len(self.columns)), dtype=np.float64)
        for index, column in enumerate(self.columns):
            series = X[column.name]
            if column.kind == "numeric":
                matrix[:, index] = series.to_numpy(dtype=np.float64, na_value=np.nan)
            elif column.categories is None:
                matrix[:, index] = category_codes(column.name, series)
            else:
                values = series.astype(object)
                if not isinstance(series.dtype, pd.CategoricalDtype):
                    values = values.where(series.isna(), series.astype(str))
                codes = pd.Index(list(column.categories), dtype=object).get_indexer(values)
                matrix[:, index] = np.where(codes < 0, np.nan, codes)
        return matrix


class LightGBMPoisson:
    """Gradient-boosted trees with the Poisson objective (LightGBM).

    The model is ``claim_count ~ Poisson(exposure * exp(F(x)))`` with ``F`` a
    sum of regression trees. The exposure enters as an offset: the booster
    starts from ``init_score = log(exposure) + log(sum(N) / sum(e))`` and the
    trees learn the deviation of the log frequency from the overall one.
    `predict` returns annual frequencies and does not use the exposure.

    All columns of ``X`` are used. ``vehicle_brand``, ``fuel`` and ``region``
    (and any other unordered categorical or string column) are LightGBM
    categorical features; ``area`` (and any other ordered categorical) enters
    by its rank; numeric columns enter as they are, and missing numeric values
    are left to LightGBM.

    The hyperparameters are fixed (D-022): the defaults are `DEFAULT_PARAMS`,
    the only place where they are set, and they are not tuned to a task. The
    objective, ``deterministic=True`` and ``force_row_wise=True`` cannot be
    changed. With the default single thread and seed, two fits on the same
    data give identical predictions.

    Needs the ``baselines`` extra (lightgbm).

    Parameters
    ----------
    **params
        Overrides of `DEFAULT_PARAMS`, by keyword: ``num_boost_round`` (400),
        ``learning_rate`` (0.05), ``num_leaves`` (16), ``min_data_in_leaf``
        (200), ``min_sum_hessian_in_leaf`` (5.0), ``lambda_l2`` (1.0),
        ``feature_fraction`` (0.8), ``bagging_fraction`` (0.8),
        ``bagging_freq`` (1), ``max_bin`` (255), ``cat_smooth`` (10.0),
        ``cat_l2`` (10.0), ``min_data_per_group`` (100), ``seed`` (0) and
        ``num_threads`` (1). They have the meaning LightGBM gives them.

    Attributes
    ----------
    params : dict
        The hyperparameters in use: `DEFAULT_PARAMS` with the overrides.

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
    >>> import numpy as np
    >>> from insbench.baselines import LightGBMPoisson
    >>> from insbench.portfolio import sample_exposure, sample_features
    >>> from insbench.rng import sample_stream
    >>> from insbench.task import Dataset
    >>> n = 5000
    >>> X = sample_features(
    ...     lambda name: sample_stream(0, "features", name), n, dependence_strength=1.0
    ... )
    >>> exposure = sample_exposure(
    ...     lambda name: sample_stream(0, "exposure", name), n, full_year_share=0.25
    ... )
    >>> young = X["driver_age"].to_numpy() < 40
    >>> strong = X["vehicle_power"].to_numpy() >= 7
    >>> rate = np.where(young & strong, 0.6, 0.08)  # an interaction
    >>> counts = sample_stream(0, "claims").poisson(exposure * rate)
    >>> data = Dataset(np.arange(1, n + 1), X, exposure, counts)
    >>> model = LightGBMPoisson(num_boost_round=50).fit(data)
    >>> model
    LightGBMPoisson(num_boost_round=50)
    >>> model.feature_names[:3]
    ('driver_age', 'licence_years', 'bonus_malus')
    >>> prediction = model.predict(data)
    >>> prediction.shape, bool((prediction > 0).all())
    ((5000,), True)
    >>> bool(prediction[young & strong].mean() > 2 * prediction[~(young & strong)].mean())
    True
    """

    def __init__(self, **params: Any) -> None:
        unknown = [name for name in params if name not in DEFAULT_PARAMS]
        if unknown:
            close = difflib.get_close_matches(unknown[0], list(DEFAULT_PARAMS), n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            raise ValueError(
                f"unknown hyperparameter {unknown[0]!r}{hint}; "
                f"LightGBMPoisson accepts: {', '.join(DEFAULT_PARAMS)}"
            )
        checked = {name: _check_param(name, value) for name, value in params.items()}
        optional_import("lightgbm", "LightGBMPoisson")
        self.params: dict[str, Any] = {**DEFAULT_PARAMS, **checked}
        self._encoder: _Encoder | None = None
        self._booster: Any = None
        self._log_base_rate = 0.0

    def __repr__(self) -> str:
        changed = {k: v for k, v in self.params.items() if v != DEFAULT_PARAMS[k]}
        return f"LightGBMPoisson({', '.join(f'{k}={v!r}' for k, v in changed.items())})"

    def fit(self, data: Dataset) -> Self:
        """Train the booster.

        Parameters
        ----------
        data : Dataset
            Training data. The exposure enters through the initial score
            ``log(exposure)``.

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
            If the dataset is empty or has no claims.
        """
        lightgbm = optional_import("lightgbm", "LightGBMPoisson")
        dataset = check_dataset(data, "LightGBMPoisson.fit")
        counts, exposure = training_arrays(dataset, "LightGBMPoisson")
        check_column_names(dataset.X, "LightGBMPoisson")
        encoder = _Encoder(dataset.X)
        log_base_rate = math.log(float(counts.sum() / exposure.sum()))
        params = {**self.params, **_FIXED_PARAMS}
        rounds = int(params.pop("num_boost_round"))
        train_set = lightgbm.Dataset(
            encoder.matrix(dataset.X),
            label=counts,
            init_score=np.log(exposure) + log_base_rate,
            feature_name=list(encoder.names),
            categorical_feature=encoder.categorical,
            params=params,
            free_raw_data=True,
        )
        booster = lightgbm.train(params, train_set, num_boost_round=rounds)
        self._encoder, self._booster, self._log_base_rate = encoder, booster, log_base_rate
        return self

    def predict(self, data: Dataset) -> FloatArray:
        """Predict the annual claim frequency of every policy.

        Parameters
        ----------
        data : Dataset
            Policies to predict for. Only ``data.X`` is read: the prediction is
            a rate per unit of exposure and does not depend on the exposure or
            the claim counts of `data`. A categorical value that was not seen
            when fitting is treated as missing.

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
        """
        encoder, booster = self._fitted()
        dataset = check_dataset(data, "LightGBMPoisson.predict")
        raw = booster.predict(
            encoder.matrix(dataset.X), raw_score=True, num_threads=self.params["num_threads"]
        )
        return rate_from_log(np.asarray(raw, dtype=np.float64) + self._log_base_rate)

    def _fitted(self) -> tuple[_Encoder, Any]:
        if self._encoder is None or self._booster is None:
            raise not_fitted("LightGBMPoisson")
        return self._encoder, self._booster

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Columns of ``X`` the model was fitted with, in the order of the booster."""
        return self._fitted()[0].names

    @property
    def booster(self) -> Any:
        """The fitted ``lightgbm.Booster``, e.g. for feature importances.

        Its raw score is the log frequency relative to the overall frequency of
        the training data; `predict` adds that constant back.
        """
        return self._fitted()[1]
