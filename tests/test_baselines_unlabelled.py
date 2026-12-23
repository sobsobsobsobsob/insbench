"""The baselines on an unlabelled dataset (spec §14.10.2, B5, D-175).

A dataset without claim counts (the published test part of a hidden suite task) can be
predicted by every baseline, with the predictions of the same rows with counts; every ``fit``
refuses it with one message, right after the type check of the dataset.
"""

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from insbench import Dataset, Task, make_task
from insbench.baselines import (
    GammaGLM,
    LightGBMPoisson,
    LightGBMTweedie,
    Null,
    Oracle,
    PoissonGAM,
    PoissonGLM,
    PoissonGLMM,
)

# name -> (factory of an unfitted model of a task, optional dependency or None)
MODELS: dict[str, tuple[Callable[[Task], Any], str | None]] = {
    "Null": (lambda task: Null(), None),
    "Null-severity": (lambda task: Null(target="severity"), None),
    "Null-pure_premium": (lambda task: Null(target="pure_premium"), None),
    "Oracle": (lambda task: Oracle(task), None),
    "Oracle-pure_premium": (lambda task: Oracle(task, target="pure_premium"), None),
    "PoissonGLM": (lambda task: PoissonGLM(), "statsmodels"),
    "PoissonGAM": (lambda task: PoissonGAM(), "statsmodels"),
    "GammaGLM": (lambda task: GammaGLM(), "statsmodels"),
    "PoissonGLMM": (lambda task: PoissonGLMM(), None),
    "LightGBMPoisson": (lambda task: LightGBMPoisson(num_boost_round=20), "lightgbm"),
    "LightGBMTweedie": (lambda task: LightGBMTweedie(num_boost_round=20), "lightgbm"),
}


def _b5(subject: str) -> str:
    return re.escape(f"{subject} needs claim counts; this dataset has none (an unlabelled part)")


def _unlabelled(data: Dataset) -> Dataset:
    return Dataset(data.policy_id, data.X, data.exposure, None, start_date=data.start_date)


def _model(name: str, task: Task) -> Any:
    factory, dependency = MODELS[name]
    if dependency is not None:
        pytest.importorskip(dependency)
    return factory(task)


# Level 0, and level 4 (missing values, misrecorded cells, copy records, misrecorded exposure)
# with 24 vehicle models and no postcodes, so that the fits are quick and do not warn.
@pytest.fixture(scope="module", params=[0, 4])
def task(request: pytest.FixtureRequest) -> Task:
    overrides = {"n_vehicle_models": 24, "n_postcodes": 0, "postcode_weight": 0.0}
    level = request.param
    return make_task(
        level, n_policies=10_000, dgp_seed=0, seed=0, overrides=overrides if level else None
    )


@pytest.mark.parametrize("name", list(MODELS))
def test_every_baseline_predicts_an_unlabelled_part(task: Task, name: str) -> None:
    train, test = task.split()
    model = _model(name, task)
    model.fit(train)
    unlabelled = _unlabelled(test)
    prediction = model.predict(unlabelled)
    np.testing.assert_array_equal(prediction, model.predict(test))
    assert prediction.shape == (len(test),)


@pytest.mark.parametrize("name", list(MODELS))
def test_every_fit_refuses_an_unlabelled_part(task: Task, name: str) -> None:
    train, _ = task.split()
    model = _model(name, task)
    subject = f"{type(model).__name__}.fit"
    with pytest.raises(ValueError, match=_b5(subject)):
        model.fit(_unlabelled(train))
    # The check comes right after the type check of the dataset and before any other: an empty
    # unlabelled dataset gets this message, not that of an empty one.
    empty = Dataset(train.policy_id[:0], train.X.iloc[:0], train.exposure[:0], None)
    with pytest.raises(ValueError, match=_b5(subject)):
        model.fit(empty)
    with pytest.raises(TypeError):
        model.fit(train.to_frame())
