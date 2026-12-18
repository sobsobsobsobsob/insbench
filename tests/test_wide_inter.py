"""The wide ``inter`` component (spec §14.2.6, §14.2.7; DW F7).

Step A (the 35 pairs, the product form) is part of ``"wide"``; step B (factor forms and the
minimum) sits behind the private flag ``insbench.components.inter._WIDE_FORMS`` until the
step-B rule is measured (spec §14.2.11, step 1f), so its tests set the flag. Tuning worlds
only (dgp_seed 0-99, D-157; 0-199 is for the margin test of the candidate rule alone).
"""

import dataclasses
import itertools
import json
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from insbench.components import FeatureView, Reference
from insbench.components import inter as inter_module
from insbench.components._numerics import MAX_CONDITION, moments, saturate
from insbench.components.inter import (
    ALL_PAIRS,
    EXCLUDED_PAIRS,
    FORM_PROBABILITIES,
    HUMP_WIDTH_RANGE,
    PAIR_LISTS,
    PAIRS,
    PRIOR_FEATURES,
    PRODUCT_PROBABILITY,
    THRESHOLD_QUANTILE_RANGE,
    THRESHOLD_SLOPE_RANGE,
    WIDE_PAIRS,
    FactorForm,
    InterComponent,
    InterTerm,
    build_inter,
    select_terms,
)
from insbench.components.shapes import log_uniform_at, uniform_at
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    FEATURE_RANGE,
    NUMERIC_FEATURES,
    transform,
)
from insbench.rng import world_stream
from insbench.world import reference_sample

TOLERANCE = 1e-9
LINEAR_ORDER = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
YOUTH = WIDE_PAIRS.index(("driver_age", "vehicle_power"))


@pytest.fixture(scope="module")
def reference() -> Reference:
    return Reference(*reference_sample(11, n_ref=20_000))


@pytest.fixture
def step_b(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inter_module, "_WIDE_FORMS", True)


class _Spy:
    """A generator that records its draws: (stream, method, how many numbers)."""

    def __init__(self, generator: np.random.Generator, name: str, calls: list[Any]) -> None:
        self._generator = generator
        self._name = name
        self._calls = calls

    def __getattr__(self, method: str) -> Any:
        target = getattr(self._generator, method)

        def call(*args: Any, **kwargs: Any) -> Any:
            out = target(*args, **kwargs)
            self._calls.append((self._name, method, int(np.size(out))))
            return out

        return call


class _Streams:
    """The streams of `insbench.components.inter`: their creation order and their draws."""

    def __init__(self) -> None:
        self.created: list[str] = []
        self.draws: list[tuple[str, str, int]] = []

    def __call__(self, dgp_seed: int, root: str, *sub: str) -> Any:
        name = "/".join((root, *sub))
        self.created.append(name)
        return _Spy(world_stream(dgp_seed, root, *sub), name, self.draws)

    def of(self, name: str) -> list[tuple[str, int]]:
        return [(method, size) for stream, method, size in self.draws if stream == name]


@pytest.fixture
def streams(monkeypatch: pytest.MonkeyPatch) -> _Streams:
    spy = _Streams()
    monkeypatch.setattr(inter_module, "world_stream", spy)
    return spy


class _Fixed:
    """A stand-in for ``term_<kk>/wide`` that returns given uniforms."""

    def __init__(self, values: list[float]) -> None:
        self._values = np.array(values, dtype=np.float64)

    def random(self, size: int) -> np.ndarray:
        assert size == 9
        return self._values.copy()


def _stub_forms(monkeypatch: pytest.MonkeyPatch, values: list[float]) -> None:
    real = inter_module.world_stream

    def stream(dgp_seed: int, root: str, *sub: str) -> Any:
        if sub and sub[-1] == "wide":
            return _Fixed(values)
        return real(dgp_seed, root, *sub)

    monkeypatch.setattr(inter_module, "world_stream", stream)


def _own_additive_basis(inter: InterComponent, view: FeatureView) -> np.ndarray:
    """The intercept, the level indicators of the categorical term features, the basis."""
    columns = [np.ones(view.n)]
    for name in inter.features:
        if name in CATEGORIES:
            codes = view.codes(name)
            columns.extend((codes == level).astype(float) for level in range(len(CATEGORIES[name])))
    return np.column_stack([*columns, inter.basis(view)])


def _check_pure_interaction(inter: InterComponent, reference: Reference) -> None:
    """z_inter has mean 0 and sd 1 on R and is orthogonal to its own additive functions."""
    z = inter(reference.view)
    assert abs(float(np.mean(z))) < TOLERANCE
    assert abs(moments(z)[1] - 1.0) < TOLERANCE
    block = _own_additive_basis(inter, reference.view)
    scale = np.sqrt(np.mean(block * block, axis=0))
    assert float(np.abs(block.T.dot(z) / len(z) / scale).max()) < TOLERANCE
    assert 1.0 <= inter.condition < MAX_CONDITION


def _other_values(frame: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Return `frame` with new values of the features `names`, drawn over their whole range."""
    generator = np.random.default_rng(0)
    changed = frame.copy()
    for name in names:
        if name in CATEGORIES:
            levels = generator.choice(np.array(CATEGORIES[name]), len(frame))
            changed[name] = pd.Categorical(levels, categories=CATEGORIES[name])
        elif name == "density":
            changed[name] = np.exp(
                generator.uniform(0.0, np.log(FEATURE_RANGE[name][1]), len(frame))
            )
        else:
            low, high = FEATURE_RANGE[name]
            changed[name] = generator.integers(int(low), int(high), endpoint=True, size=len(frame))
    return changed


def _interaction_contrast(
    evaluate: Callable[[FeatureView], np.ndarray],
    frame: pd.DataFrame,
    first: tuple[str, float, float],
    second: tuple[str, float, float],
) -> np.ndarray:
    """Return f(a1, b1) - f(a2, b1) - f(a1, b2) + f(a2, b2) for every policy of `frame`."""
    (a, a1, a2), (b, b1, b2) = first, second

    def at(x: float, y: float) -> np.ndarray:
        return evaluate(FeatureView(frame.assign(**{a: x, b: y})))

    return at(a1, b1) - at(a2, b1) - at(a1, b2) + at(a2, b2)


# --- the pair list ---------------------------------------------------------------------------


def test_wide_pairs():
    assert len(ALL_PAIRS) == 36
    assert tuple(itertools.combinations(LINEAR_ORDER, 2)) == ALL_PAIRS
    assert frozenset({("driver_age", "licence_years")}) == EXCLUDED_PAIRS
    assert len(WIDE_PAIRS) == 35
    assert (
        tuple(pair for pair in ALL_PAIRS if pair != ("driver_age", "licence_years")) == WIDE_PAIRS
    )
    kinds = [sum(name in CATEGORIES for name in pair) for pair in WIDE_PAIRS]
    assert (kinds.count(0), kinds.count(1), kinds.count(2)) == (14, 18, 3)
    # Factors in the order of the linear design, not that of the whitelist.
    assert ("vehicle_age", "density") in WIDE_PAIRS
    assert ("density", "vehicle_age") not in WIDE_PAIRS
    assert {frozenset(pair) for pair in PAIRS} <= {frozenset(pair) for pair in WIDE_PAIRS}
    # The youth term holds driver_age and vehicle_power, index 2 counted from 0.
    assert YOUTH == 2
    assert [i for i, pair in enumerate(WIDE_PAIRS) if set(pair) >= PRIOR_FEATURES] == [2]
    assert PAIR_LISTS == ("whitelist", "wide")


# --- selection --------------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["frequency", "severity"])
def test_pairs_wide_draws_35_uniforms_instead_of_pairs(streams, target):
    root = "inter" if target == "frequency" else "sev_inter"
    chosen = select_terms(4, 2, 5, target=target, world_structure="wide")
    assert streams.created == [f"{root}/pairs_wide"]
    assert streams.draws == [(f"{root}/pairs_wide", "random", 35)]
    ranks = world_stream(4, root, "pairs_wide").random(35)
    assert chosen == tuple(int(i) for i in np.argsort(ranks, kind="stable")[:5])
    streams.created.clear()
    streams.draws.clear()
    select_terms(4, 2, 5, target=target)
    assert streams.draws == [(f"{root}/pairs", "random", len(PAIRS))]


@pytest.mark.parametrize("seed", range(10))
def test_wide_selection_is_prefix_stable(seed):
    full = select_terms(seed, 2, len(WIDE_PAIRS), world_structure="wide")
    assert sorted(full) == list(range(len(WIDE_PAIRS)))
    for n_terms in range(len(WIDE_PAIRS) + 1):
        assert select_terms(seed, 2, n_terms, world_structure="wide") == full[:n_terms]


def test_the_excluded_pair_is_never_selected():
    for seed in range(100):
        for position in select_terms(seed, 2, 8, world_structure="wide"):
            assert WIDE_PAIRS[position] not in EXCLUDED_PAIRS
            assert WIDE_PAIRS[position] != ("driver_age", "licence_years")


def test_wide_selection_refuses_order_3_and_too_many_terms(reference):
    message = r"^world_structure 'wide' requires interaction_order 2, got interaction_order = 3$"
    with pytest.raises(ValueError, match=message):
        select_terms(0, 3, 2, world_structure="wide")
    with pytest.raises(ValueError, match=message):
        build_inter(0, reference, order=3, n_terms=2, world_structure="wide")
    with pytest.raises(ValueError, match="n_interactions must be from 0 to 35, got 36"):
        select_terms(0, 2, 36, world_structure="wide")
    with pytest.raises(ValueError, match=r"got 'Wide' \(did you mean 'wide'\?\)"):
        select_terms(0, 2, 2, world_structure="Wide")
    with pytest.raises(TypeError, match="world_structure must be a str"):
        build_inter(0, reference, order=2, n_terms=2, world_structure=None)  # type: ignore[arg-type]


# --- step A -------------------------------------------------------------------------------------


@pytest.mark.parametrize("position", range(35))
def test_every_pair_builds_within_the_guards(reference, position):
    inter = build_inter(
        position, reference, order=2, n_terms=1, positions=[position], world_structure="wide"
    )
    assert inter.pairs == "wide"
    assert inter.positions == (position,)
    term = inter.terms[0]
    assert term.features == WIDE_PAIRS[position]
    assert term.forms is None
    assert term.combine == "product"
    assert term.youth == (position == YOUTH)
    _check_pure_interaction(inter, reference)


@pytest.mark.parametrize("seed", [0, 5])
def test_wide_inter_depends_only_on_the_features_of_its_terms(reference, seed):
    inter = build_inter(seed, reference, order=2, n_terms=3, world_structure="wide")
    _check_pure_interaction(inter, reference)
    frame = reference.view._frame.head(500)
    z = inter(FeatureView(frame))
    others = [name for name in LINEAR_ORDER if name not in inter.features]
    assert others
    np.testing.assert_array_equal(inter(FeatureView(_other_values(frame, others))), z)
    for name in inter.features:
        changed = inter(FeatureView(_other_values(frame, [name])))
        assert float(np.abs(changed - z).max()) > 1e-3, name


def test_terms_are_drawn_from_term_streams_as_in_v04(streams, reference):
    inter = build_inter(6, reference, order=2, n_terms=4, world_structure="wide")
    expected = ["inter/pairs_wide", *(f"inter/term_{k:02d}" for k in range(1, 5))]
    assert streams.created == expected
    for number, term in enumerate(inter.terms, start=1):
        draws = [("uniform", 1)]
        draws += [("standard_normal", len(CATEGORIES[n])) for n in term.features if n in CATEGORIES]
        draws += [("random", 1)]
        assert streams.of(f"inter/term_{number:02d}") == draws


def test_the_first_terms_do_not_depend_on_the_number_of_terms(reference):
    small = build_inter(9, reference, order=2, n_terms=2, world_structure="wide")
    large = build_inter(9, reference, order=2, n_terms=8, world_structure="wide")
    for a, b in zip(small.terms, large.terms[:2], strict=True):
        assert a.to_dict() == b.to_dict()


def test_youth_term_at_position_2(reference):
    seeds = [s for s in range(40) if YOUTH in select_terms(s, 2, 3, world_structure="wide")]
    assert seeds
    centre_age, _ = reference.moments("driver_age")
    centre_power, _ = reference.moments("vehicle_power")
    frame = reference.view._frame.head(5)
    for seed in seeds[:5]:
        inter = build_inter(seed, reference, order=2, n_terms=3, world_structure="wide")
        term = next(term for term in inter.terms if term.index - 1 == YOUTH)
        assert (term.youth, term.sign) == (True, 1)
        assert all(not other.youth for other in inter.terms if other is not term)
        splines = tuple(s for s in inter.splines if s.feature in term.features)
        alone = dataclasses.replace(
            inter, terms=(term,), splines=splines, fit=np.zeros(len(inter.fit))
        )
        for age, power in itertools.product((18.0, 25.0), (12.0, 15.0)):
            contrast = _interaction_contrast(
                alone.raw,
                frame,
                ("driver_age", age, centre_age),
                ("vehicle_power", power, centre_power),
            )
            assert (contrast > 0).all(), (seed, age, power)


def test_card_round_trip_and_the_pairs_key(reference):
    inter = build_inter(3, reference, order=2, n_terms=5, world_structure="wide")
    data = json.loads(json.dumps(inter.to_dict()))
    assert list(data) == ["order", "terms", "numeric", "fit", "mean", "sd", "condition", "pairs"]
    assert data["pairs"] == "wide"
    assert all("forms" not in term and "combine" not in term for term in data["terms"])
    again = InterComponent.from_dict(data)
    assert again.pairs == "wide"
    np.testing.assert_array_equal(again(reference.view), inter(reference.view))
    narrow = build_inter(3, reference, order=2, n_terms=5)
    assert narrow.pairs == "whitelist"
    assert "pairs" not in narrow.to_dict()
    assert InterComponent.from_dict(narrow.to_dict()).pairs == "whitelist"
    assert (
        narrow.to_dict()
        == build_inter(3, reference, order=2, n_terms=5, world_structure="narrow").to_dict()
    )


def test_the_pairs_field_and_its_validator(reference):
    inter = build_inter(3, reference, order=2, n_terms=3, world_structure="wide")
    assert any(WIDE_PAIRS[p] not in PAIRS for p in inter.positions)
    with pytest.raises(ValueError, match="pairs must be one of"):
        dataclasses.replace(inter, pairs="all")
    with pytest.raises(ValueError, match="distinct entries of the order-2 whitelist"):
        dataclasses.replace(inter, pairs="whitelist")
    data = inter.to_dict()
    data["terms"][0]["index"] = data["terms"][0]["index"] % 35 + 1  # another pair's position
    with pytest.raises(ValueError, match="distinct entries of the order-2 wide pair list"):
        InterComponent.from_dict(data)
    triples = build_inter(3, reference, order=3, n_terms=2)
    with pytest.raises(ValueError, match="the wide pair list requires order 2, got 3"):
        dataclasses.replace(triples, pairs="wide")


# --- drift ----------------------------------------------------------------------------------------


def test_drift_reuses_the_positions_in_wide_pairs(streams, reference):
    base = build_inter(8, reference, order=2, n_terms=4, world_structure="wide")
    streams.created.clear()
    drift = build_inter(
        8,
        reference,
        order=2,
        n_terms=4,
        target="drift",
        positions=base.positions,
        world_structure="wide",
        base=base,
    )
    assert (drift.pairs, drift.target, drift.positions) == ("wide", "drift", base.positions)
    assert [t.features for t in drift.terms] == [t.features for t in base.terms]
    assert [t.weight for t in drift.terms] != [t.weight for t in base.terms]
    assert streams.created == [f"drift_inter/term_{k:02d}" for k in range(1, 5)]
    _check_pure_interaction(drift, reference)


def test_drift_of_a_wide_world_checks_base_and_positions(reference):
    base = build_inter(8, reference, order=2, n_terms=3, world_structure="wide")
    other = tuple(reversed(base.positions))
    with pytest.raises(ValueError, match="has the base world's positions"):
        build_inter(
            8,
            reference,
            order=2,
            n_terms=3,
            target="drift",
            positions=other,
            world_structure="wide",
            base=base,
        )
    with pytest.raises(ValueError, match="shares the base structure: pass base"):
        build_inter(
            8,
            reference,
            order=2,
            n_terms=3,
            target="drift",
            positions=base.positions,
            world_structure="wide",
        )
    with pytest.raises(ValueError, match="pass their whitelist positions"):
        build_inter(
            8, reference, order=2, n_terms=3, target="drift", world_structure="wide", base=base
        )
    narrow = build_inter(8, reference, order=2, n_terms=3)
    with pytest.raises(TypeError, match="base must be the wide inter component"):
        build_inter(
            8,
            reference,
            order=2,
            n_terms=3,
            target="drift",
            positions=narrow.positions,
            world_structure="wide",
            base=narrow,
        )
    with pytest.raises(ValueError, match="base is only for the drift world of a wide world"):
        build_inter(8, reference, order=2, n_terms=3, world_structure="wide", base=base)


# --- step B ---------------------------------------------------------------------------------------


def test_step_b_is_off_by_default(streams, reference):
    assert inter_module._WIDE_FORMS is False
    inter = build_inter(2, reference, order=2, n_terms=4, world_structure="wide")
    assert all(term.forms is None for term in inter.terms)
    assert not any(name.endswith("/wide") for name in streams.created)


def test_step_b_constants():
    assert dict(FORM_PROBABILITIES) == {"linear": 0.4, "threshold": 0.3, "hump": 0.3}
    assert THRESHOLD_QUANTILE_RANGE == (0.2, 0.8)
    assert THRESHOLD_SLOPE_RANGE == (2.0, 6.0)
    assert HUMP_WIDTH_RANGE == (0.5, 1.5)
    assert PRODUCT_PROBABILITY == 0.6
    # The edges of the forms are written out (0.4 + 0.3 is not 0.7 in floating point); they
    # must follow the probabilities if those move (spec §14.2.10, tuned by WIDE-T).
    linear, threshold = FORM_PROBABILITIES["linear"], FORM_PROBABILITIES["threshold"]
    edges = inter_module._FORM_EDGES
    assert abs(edges[0] - linear) < 1e-12
    assert abs(edges[1] - (linear + threshold)) < 1e-12
    assert math.fsum(FORM_PROBABILITIES.values()) == pytest.approx(1.0, abs=1e-12)


def _expected_location(reference: Reference, name: str, q: float) -> float:
    values, counts = reference.distinct(name)
    cumulative = np.cumsum(counts)
    point = values[int(np.argmax(cumulative >= q * reference.n))]
    centre, scale = reference.moments(name)
    return (float(transform(name, np.array([point]))[0]) - centre) / scale


def _check_forms(term: InterTerm, x: np.ndarray, reference: Reference) -> None:
    """The forms and combination of `term` follow its nine uniforms (spec §14.2.6)."""
    youth = term.youth
    combine = "product" if youth or x[0] < 0.6 else "minimum"
    assert term.combine == combine
    assert term.forms is not None
    assert tuple(term.forms) == tuple(n for n in term.features if n not in CATEGORIES)
    for position, name in enumerate(term.features):
        if name in CATEGORIES:
            continue
        x_form, x_p1, x_p2, x_or = x[1 + 4 * position : 5 + 4 * position]
        form = term.forms[name]
        expected = "linear" if x_form < 0.4 else "threshold" if x_form < 0.7 or youth else "hump"
        assert form.form == expected
        assert form.orientation == (1 if youth or x_or < 0.5 else -1)
        if expected == "linear":
            assert (form.q, form.location, form.mean, form.sd) == (None, None, None, None)
            continue
        assert form.q == uniform_at(0.2, 0.8, float(x_p1))
        assert form.location == _expected_location(reference, name, form.q)
        if expected == "threshold":
            assert form.kappa == log_uniform_at(2.0, 6.0, float(x_p2))
            assert form.width is None
        else:
            assert form.width == uniform_at(0.5, 1.5, float(x_p2))
            assert form.kappa is None
        h = form.h(reference.standardised(name))
        assert form.mean == pytest.approx(float(np.mean(h)), abs=1e-12)
        assert form.sd == pytest.approx(moments(h)[1], rel=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_step_b_draws_forms_from_term_wide_streams(step_b, streams, reference, seed):
    inter = build_inter(seed, reference, order=2, n_terms=4, world_structure="wide")
    expected = ["inter/pairs_wide"]
    for number in range(1, 5):
        expected += [f"inter/term_{number:02d}", f"inter/term_{number:02d}/wide"]
    assert streams.created == expected
    for number, term in enumerate(inter.terms, start=1):
        assert streams.of(f"inter/term_{number:02d}/wide") == [("random", 9)]
        x = world_stream(seed, "inter", f"term_{number:02d}", "wide").random(9)
        _check_forms(term, x, reference)
    _check_pure_interaction(inter, reference)


def test_step_b_uses_every_form_and_both_combinations(step_b, reference):
    forms, combinations = set(), set()
    for seed in range(12):
        inter = build_inter(seed, reference, order=2, n_terms=8, world_structure="wide")
        for term in inter.terms:
            assert term.forms is not None
            forms |= {form.form for form in term.forms.values()}
            combinations.add(term.combine)
            orientations = {form.orientation for form in term.forms.values()}
            if term.youth:
                assert orientations <= {1}
    assert forms == {"linear", "threshold", "hump"}
    assert combinations == {"product", "minimum"}


FORM_DRAWS = {"linear": 0.1, "threshold": 0.5, "hump": 0.8}


@pytest.mark.parametrize("combine", [0.1, 0.9])  # product, minimum
@pytest.mark.parametrize("form", list(FORM_DRAWS))
def test_every_pair_form_and_combination_builds_within_the_guards(
    step_b, monkeypatch, reference, form, combine
):
    x = [combine, FORM_DRAWS[form], 0.3, 0.6, 0.8, FORM_DRAWS[form], 0.7, 0.2, 0.2]
    _stub_forms(monkeypatch, x)
    for position in range(len(WIDE_PAIRS)):
        inter = build_inter(
            position, reference, order=2, n_terms=1, positions=[position], world_structure="wide"
        )
        term = inter.terms[0]
        _check_forms(term, np.array(x), reference)
        _check_pure_interaction(inter, reference)


def test_youth_forms_are_monotone_products(step_b, monkeypatch, reference):
    # A hump draw becomes a threshold with the same uniforms; the orientation is +1 and
    # the combination the product, whatever x_or and x_0 say.
    x = [0.9, 0.8, 0.3, 0.6, 0.9, 0.95, 0.7, 0.2, 0.9]
    _stub_forms(monkeypatch, x)
    inter = build_inter(0, reference, order=2, n_terms=1, positions=[YOUTH], world_structure="wide")
    term = inter.terms[0]
    assert (term.youth, term.sign, term.combine) == (True, 1, "product")
    assert term.forms is not None
    assert {name: form.form for name, form in term.forms.items()} == {
        "driver_age": "threshold",
        "vehicle_power": "threshold",
    }
    assert {form.orientation for form in term.forms.values()} == {1}
    assert term.forms["driver_age"].kappa == log_uniform_at(2.0, 6.0, 0.6)
    _check_pure_interaction(inter, reference)
    # The driver-age factor is reversed: young drivers in powerful cars carry the risk.
    # `raw` is the signed, weighted term without the additive fit, which the contrast ignores.
    frame = reference.view._frame.head(5)
    contrast = _interaction_contrast(
        inter.raw, frame, ("driver_age", 18.0, 80.0), ("vehicle_power", 15.0, 4.0)
    )
    assert (contrast > 0).all()


def test_step_b_evaluation_matches_the_construction(step_b, reference):
    # The products evaluated from the card (InterComponent.raw) are those the builder
    # standardised: each term's product has the stored mean and sd on R.
    inter = build_inter(5, reference, order=2, n_terms=6, world_structure="wide")
    view = reference.view
    for term in inter.terms:
        product = None
        for name in term.features:
            if name in term.scores:
                factor = saturate(term.scores[name])[view.codes(name)]
            else:
                factor = term.factor(name, reference.standardised(name))
            product = term.combined(product, factor)
        assert product is not None
        assert float(np.mean(product)) == pytest.approx(term.mean, abs=1e-12)
        assert moments(product)[1] == pytest.approx(term.sd, rel=1e-12)


def test_step_b_card_round_trip(step_b, reference):
    inter = build_inter(4, reference, order=2, n_terms=8, world_structure="wide")
    data = json.loads(json.dumps(inter.to_dict()))
    seen_minimum = False
    for entry, term in zip(data["terms"], inter.terms, strict=True):
        assert term.forms is not None
        assert list(entry["forms"]) == list(term.forms)
        assert ("combine" in entry) == (term.combine == "minimum")
        seen_minimum |= term.combine == "minimum"
        for name, form in entry["forms"].items():
            if form["form"] == "linear":
                assert form == {"form": "linear", "orientation": term.forms[name].orientation}
            else:
                assert {"form", "q", "orientation"} <= set(form)
                assert ("kappa" in form) == (form["form"] == "threshold")
                assert ("width" in form) == (form["form"] == "hump")
    assert seen_minimum
    again = InterComponent.from_dict(data)
    assert again.to_dict() == inter.to_dict()
    np.testing.assert_array_equal(again(reference.view), inter(reference.view))


def test_step_b_drift_copies_forms(step_b, streams, reference):
    base = build_inter(4, reference, order=2, n_terms=5, world_structure="wide")
    streams.created.clear()
    drift = build_inter(
        4,
        reference,
        order=2,
        n_terms=5,
        target="drift",
        positions=base.positions,
        world_structure="wide",
        base=base,
    )
    assert streams.created == [f"drift_inter/term_{k:02d}" for k in range(1, 6)]
    for ours, theirs in zip(drift.terms, base.terms, strict=True):
        assert ours.combine == theirs.combine
        assert ours.to_dict()["forms"] == theirs.to_dict()["forms"]
        assert ours.weight != theirs.weight
    _check_pure_interaction(drift, reference)


# --- validators of the forms -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "error", "match"),
    [
        ({"form": "wave", "orientation": 1}, ValueError, "the form must be one of"),
        ({"form": "linear", "orientation": 0}, ValueError, "orientation must be"),
        ({"form": "linear", "orientation": True}, ValueError, "orientation must be"),
        ({"form": "linear", "orientation": 1, "q": 0.5}, ValueError, "has no q"),
        ({"form": "threshold", "orientation": 1, "q": 0.5}, ValueError, "needs kappa"),
        (
            {
                "form": "threshold",
                "orientation": 1,
                "q": 0.5,
                "kappa": 2.0,
                "location": 0.0,
                "mean": 0.0,
                "sd": 1.0,
                "width": 1.0,
            },
            ValueError,
            "has no width",
        ),
        (
            {
                "form": "hump",
                "orientation": 1,
                "q": 0.5,
                "width": -1.0,
                "location": 0.0,
                "mean": 0.0,
                "sd": 1.0,
            },
            ValueError,
            "must be positive",
        ),
        (
            {
                "form": "hump",
                "orientation": 1,
                "q": 0.5,
                "width": 1.0,
                "location": math.nan,
                "mean": 0.0,
                "sd": 1.0,
            },
            ValueError,
            "must be finite",
        ),
        (
            {
                "form": "hump",
                "orientation": 1,
                "q": "0.5",
                "width": 1.0,
                "location": 0.0,
                "mean": 0.0,
                "sd": 1.0,
            },
            TypeError,
            "must be a real number",
        ),
    ],
)
def test_factor_form_validation(fields, error, match):
    with pytest.raises(error, match=match):
        FactorForm(**fields)


def test_inter_term_checks_its_forms(step_b, reference):
    inter = build_inter(4, reference, order=2, n_terms=8, world_structure="wide")
    plain = next(t for t in inter.terms if not t.youth and len(t.forms or {}) == 2)
    assert plain.forms is not None
    with pytest.raises(ValueError, match="combine must be"):
        dataclasses.replace(plain, combine="sum")
    with pytest.raises(ValueError, match="forms must hold the numeric factors"):
        dataclasses.replace(plain, forms={})
    with pytest.raises(TypeError, match="every factor form must be a FactorForm"):
        dataclasses.replace(plain, forms=dict.fromkeys(plain.forms, "linear"))
    unformed = dataclasses.replace(plain, forms=None, combine="product")
    with pytest.raises(ValueError, match="only a term with factor forms combines by the minimum"):
        dataclasses.replace(unformed, combine="minimum")
    youth = next(
        build_inter(s, reference, order=2, n_terms=1, positions=[YOUTH], world_structure="wide")
        for s in range(1)
    ).terms[0]
    assert youth.forms is not None
    hump = FactorForm(form="hump", orientation=1, q=0.5, width=1.0, location=0.0, mean=0.5, sd=0.2)
    with pytest.raises(ValueError, match="the youth term has the product of monotone factors"):
        dataclasses.replace(youth, forms={**youth.forms, "driver_age": hump})
    with pytest.raises(ValueError, match="the youth term has the product of monotone factors"):
        dataclasses.replace(youth, combine="minimum")
    narrow = build_inter(4, reference, order=2, n_terms=2)
    formed = dataclasses.replace(
        narrow.terms[0],
        forms={
            name: FactorForm(form="linear", orientation=1)
            for name in narrow.terms[0].features
            if name not in CATEGORIES
        },
    )
    with pytest.raises(ValueError, match="only a wide component has terms with factor forms"):
        dataclasses.replace(narrow, terms=(formed, *narrow.terms[1:]))
