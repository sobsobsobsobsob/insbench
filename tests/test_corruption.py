"""Tests of insbench.corruption: the observation layer (spec §13.2-§13.5, §13.7, §13.11).

The masks themselves (blocks, mid-ranks, mechanisms) are tested in
tests/test_missingness.py; here they are tested as one step of `observe`.
"""

import ast
import inspect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench
from insbench import config, corruption, missingness, rng, timeline
from insbench.config import Knobs, resolve_knobs
from insbench.corruption import (
    COPY_ID_OFFSET,
    DEFECT_KNOBS,
    ERROR_COLUMNS,
    ERROR_FORMS,
    EXPOSURE_FORMS,
    INCONSISTENCIES,
    MAX_RECORDED_DAYS,
    ErrorCounts,
    ExposureCounts,
    MissingCounts,
    Observed,
    ObservedStatistics,
    error_columns,
    form_index,
    has_defects,
    inconsistencies,
    observe,
    out_of_range,
    overlap_days,
    record_layout,
    recorded_days,
    shift_level,
    substitute_digit,
)
from insbench.geography import geometry, postcode_table
from insbench.missingness import BLOCKS, eligible_columns, missing_blocks, missing_dtypes
from insbench.missingness import missing_masks as block_masks
from insbench.portfolio import (
    CATEGORIES,
    FEATURE_RANGE,
    FEATURES,
    NUMERIC_FEATURES,
    ORDERED_FEATURES,
    vehicle_model_catalogue,
)
from insbench.rng import sample_stream

Clean = tuple[pd.DataFrame, np.ndarray, np.ndarray]

MECHANISMS = ("MCAR", "MAR", "MNAR")
SUBSTITUTION_COLUMNS = (
    "driver_age",
    "licence_years",
    "bonus_malus",
    "vehicle_age",
    "vehicle_power",
)
ALL_FOUR = {
    "missing_rate": 0.1,
    "missing_mechanism": "MNAR",
    "error_rate": 0.1,
    "duplicate_rate": 0.1,
    "exposure_error_rate": 0.1,
}

# The table of spec §13.4, written out independently of insbench.corruption.
SPEC_FORMS = {
    "driver_age": ("substitution", "sentinel"),
    "licence_years": ("substitution",),
    "bonus_malus": ("substitution", "default"),
    "vehicle_age": ("substitution", "default", "sentinel"),
    "vehicle_power": ("substitution",),
    "vehicle_brand": ("wrong_level",),
    "fuel": ("wrong_level",),
    "region": ("wrong_level",),
    "density": ("unit",),
    "vehicle_model": ("wrong_level",),
    "postcode": ("wrong_level",),
}
SPEC_DEFAULTS = {"bonus_malus": 100, "vehicle_age": 0}


# --- helpers -------------------------------------------------------------------------


def knobs(level: int = 3, **overrides: Any) -> Knobs:
    return resolve_knobs(level, overrides)


def frame(n: int, **columns: Any) -> pd.DataFrame:
    """A clean X of the ten base features; each column a scalar or an array of length n."""
    values: dict[str, Any] = {
        "driver_age": 40,
        "licence_years": 20,
        "bonus_malus": 50,
        "vehicle_age": 5,
        "vehicle_power": 6,
        "vehicle_brand": "B01",
        "fuel": "petrol",
        "region": "R01",
        "density": 100.0,
        "area": "B",
        **columns,
    }
    data: dict[str, Any] = {}
    for name in FEATURES:
        column = np.broadcast_to(np.asarray(values[name]), (n,))
        if name in CATEGORIES:
            data[name] = pd.Categorical(
                column, categories=list(CATEGORIES[name]), ordered=name in ORDERED_FEATURES
            )
        elif name == "density":
            data[name] = column.astype(np.float64)
        else:
            data[name] = column.astype(np.int64)
    return pd.DataFrame(data)


def children(seed: int, n: int, *path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The select, form and value uniforms of a stream of spec §13.2, drawn independently."""
    select, form, value = sample_stream(seed, "corruption", *path).spawn(3)
    return select.random(n), form.random(n), value.random(n)


def raw(column: pd.Series) -> np.ndarray:
    """Codes of a categorical (-1 for NaN), values otherwise."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        return np.asarray(column.cat.codes.to_numpy(), dtype=np.int64)
    return column.to_numpy()


def differs(observed: pd.Series, clean: pd.Series) -> np.ndarray:
    """Cells whose observed value is not missing and differs from the clean value."""
    return np.asarray(observed.notna().to_numpy() & (raw(observed) != raw(clean)))


def assert_same_records(a: Observed, b: Observed) -> None:
    pd.testing.assert_frame_equal(a.X, b.X, check_exact=True)
    np.testing.assert_array_equal(a.days, b.days)
    np.testing.assert_array_equal(a.exposure, b.exposure)
    np.testing.assert_array_equal(a.duplicated, b.duplicated)


def observed(clean: Clean, seed: int = 0, level: int = 3, **overrides: Any) -> Observed:
    x, days, start = clean
    result = observe(x, days, start, knobs=knobs(level, **overrides), seed=seed)
    assert result is not None
    return result


@pytest.fixture(scope="module")
def clean() -> Clean:
    """Clean inputs of step 13: the level-3 X (hc and noise columns), D and k (spec §13.3)."""
    task = insbench.make_task(3, n_policies=3_000, dgp_seed=0, seed=0)
    data = task.data
    days = timeline.days_at_risk(data.exposure)
    start = timeline.days_from_dates(data.start_date)
    return data.X, days, start


class StreamLog:
    def __init__(self) -> None:
        self.names: list[tuple[str, ...]] = []
        self.generators = 0


@pytest.fixture
def streams(monkeypatch: pytest.MonkeyPatch) -> StreamLog:
    """Record every stream that corruption and missingness create (and every generator)."""
    log = StreamLog()

    def spy(seed: int, root: str, *sub: str) -> np.random.Generator:
        log.names.append((root, *sub))
        return sample_stream(seed, root, *sub)

    original = rng._generator

    def generator(entropy: int, key: tuple[int, ...]) -> np.random.Generator:
        log.generators += 1
        return original(entropy, key)

    monkeypatch.setattr(corruption, "sample_stream", spy)
    monkeypatch.setattr(missingness, "sample_stream", spy)
    monkeypatch.setattr(rng, "_generator", generator)
    return log


# --- hygiene: the checks of spec §13.3 (D-143) -----------------------------------------


@pytest.mark.parametrize("module", [corruption, missingness], ids=lambda m: m.__name__)
def test_module_imports_no_claims_severity_metrics_or_world(module: Any) -> None:
    forbidden = {"insbench.claims", "insbench.severity", "insbench.metrics", "insbench.world"}
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    assert imported, "the parser found no import: the test would be vacuous"
    assert not imported & forbidden


def test_observe_has_exactly_the_five_parameters() -> None:
    positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
    keyword = inspect.Parameter.KEYWORD_ONLY
    parameters = inspect.signature(observe).parameters
    assert [(name, p.kind) for name, p in parameters.items()] == [
        ("X", positional),
        ("days", positional),
        ("start_day", positional),
        ("knobs", keyword),
        ("seed", keyword),
    ]
    assert all(p.default is inspect.Parameter.empty for p in parameters.values())


def test_copy_id_offset_is_the_config_constant() -> None:
    assert COPY_ID_OFFSET == config.COPY_ID_OFFSET == 10**9
    assert isinstance(COPY_ID_OFFSET, int)


def test_defect_knobs_are_the_config_constant() -> None:
    # One source (config): coefficient_recovery reads the same tuple.
    assert DEFECT_KNOBS is config.DEFECT_KNOBS


def test_the_error_forms_are_those_of_spec_13_4() -> None:
    assert dict(ERROR_FORMS) == SPEC_FORMS
    assert tuple(SPEC_FORMS) == ERROR_COLUMNS
    assert EXPOSURE_FORMS == ("full_term", "overlap")
    assert MAX_RECORDED_DAYS == 448
    assert DEFECT_KNOBS == ("missing_rate", "error_rate", "duplicate_rate", "exposure_error_rate")


# --- no defects: None and no stream ---------------------------------------------------


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_none_and_no_stream_without_defects(
    clean: Clean, streams: StreamLog, mechanism: str
) -> None:
    x, days, start = clean
    for level in (0, 3):
        result = observe(x, days, start, knobs=knobs(level, missing_mechanism=mechanism), seed=0)
        assert result is None
    assert streams.names == []
    assert streams.generators == 0


def test_has_defects() -> None:
    assert not has_defects(knobs(3, missing_mechanism="MAR"))
    for name in DEFECT_KNOBS:
        assert has_defects(knobs(3, **{name: 0.01}))
    with pytest.raises(TypeError, match=r"knobs must be an insbench\.config\.Knobs"):
        has_defects({"missing_rate": 0.1})  # type: ignore[arg-type]


# --- streams (spec §13.2) -------------------------------------------------------------


def test_streams_are_created_in_the_order_of_spec_13_2(clean: Clean, streams: StreamLog) -> None:
    x = clean[0]
    observed(clean, **ALL_FOUR)
    expected = [
        *(("corruption", "errors", column) for column in error_columns(x.columns)),
        ("corruption", "exposure"),
        *(("corruption", "missing", block) for block in BLOCKS),
        ("corruption", "duplicates"),
    ]
    assert len(error_columns(x.columns)) == 11
    assert streams.names == expected
    assert streams.generators == len(expected)  # spawned children are not named streams


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"error_rate": 0.1}, [("corruption", "errors", c) for c in ERROR_COLUMNS[:9]]),
        ({"exposure_error_rate": 0.1}, [("corruption", "exposure")]),
        ({"missing_rate": 0.1}, [("corruption", "missing", b) for b in BLOCKS[:4]]),
        ({"duplicate_rate": 0.1}, [("corruption", "duplicates")]),
    ],
)
def test_each_defect_creates_its_own_streams_only(
    clean: Clean, streams: StreamLog, overrides: dict[str, Any], expected: list[Any]
) -> None:
    x, days, start = clean
    base = x[list(FEATURES)]  # no hc or aux column: nine error columns, four blocks
    observe(base, days, start, knobs=knobs(0, **overrides), seed=0)
    assert streams.names == expected


def test_errors_follow_the_rules_of_spec_13_4_cell_by_cell(clean: Clean) -> None:
    # An independent per-cell implementation of spec §13.4 on the three spawned children.
    x = clean[0]
    n, rho, seed = len(x), 0.3, 5
    result = observed(clean, seed=seed, error_rate=rho)
    for column in error_columns(x.columns):
        select, form, value = children(seed, n, "errors", column)
        forms = SPEC_FORMS[column]
        dtype = x[column].dtype
        levels = len(dtype.categories) if isinstance(dtype, pd.CategoricalDtype) else 0
        expected = []
        for v, s, f, w in zip(raw(x[column]).tolist(), select, form, value, strict=True):
            if not s < rho:
                expected.append(v)
                continue
            name = forms[min(len(forms) - 1, math.floor(len(forms) * f))]
            if name == "substitution":
                low, high = int(FEATURE_RANGE[column][0]), int(FEATURE_RANGE[column][1])
                digit = v % 10
                new = v - digit + (digit + 1 + min(8, math.floor(9 * w))) % 10
                new = new - 10 if new > high else new
                expected.append(new + 10 if new < low else new)
            elif name == "default":
                expected.append(SPEC_DEFAULTS[column])
            elif name == "sentinel":
                expected.append(99)
            elif name == "unit":
                expected.append(v / 100)
            else:
                expected.append((v + (-1 if w < 0.5 else 1)) % levels)
        assert raw(result.X[column]).tolist() == expected, column
        assert result.X[column].dtype == x[column].dtype
        assert result.statistics.selected_cells[column] == int(np.count_nonzero(select < rho))
    for column in ("area", "aux_01", "aux_10"):  # never eligible
        np.testing.assert_array_equal(raw(result.X[column]), raw(x[column]))


def test_artefacts_follow_the_rules_of_spec_13_5_policy_by_policy(clean: Clean) -> None:
    _, days, _ = clean
    n, epsilon, seed = days.size, 0.4, 6
    result = observed(clean, seed=seed, exposure_error_rate=epsilon)
    select, form, value = children(seed, n, "exposure")
    expected = []
    for d, s, f, w in zip(days.tolist(), select, form, value, strict=True):
        if not s < epsilon:
            expected.append(d)
        elif min(1, math.floor(2 * f)) == 0:
            expected.append(365)
        else:
            expected.append(d + 1 + min(82, math.floor(83 * w)))
    assert result.days.tolist() == expected
    np.testing.assert_array_equal(result.exposure, result.days / 365.0)
    assert result.statistics.selected_artefacts == int(np.count_nonzero(select < epsilon))


def test_copy_flags_are_one_comparison_with_the_duplicates_stream(clean: Clean) -> None:
    n = len(clean[0])
    result = observed(clean, seed=7, duplicate_rate=0.25)
    uniform = sample_stream(7, "corruption", "duplicates").random(n)
    np.testing.assert_array_equal(result.duplicated, uniform < 0.25)
    assert result.statistics.n_copies == int(np.count_nonzero(uniform < 0.25))
    assert result.statistics.n_rows == n + result.statistics.n_copies


# --- forms on hand-built inputs (spec §13.4, §13.5) -------------------------------------


@pytest.mark.parametrize("column", SUBSTITUTION_COLUMNS)
def test_substitution_exhaustively_over_the_range_and_the_nine_digits(column: str) -> None:
    low, high = int(FEATURE_RANGE[column][0]), int(FEATURE_RANGE[column][1])
    values = np.arange(low, high + 1, dtype=np.int64)
    middles = (np.arange(9) + 0.5) / 9  # j = 0..8
    out = substitute_digit(column, np.repeat(values, 9), np.tile(middles, values.size))
    out = out.reshape(values.size, 9)
    assert (out >= low).all()
    assert (out <= high).all()
    assert (out != values[:, None]).all()
    assert (np.abs(out - values[:, None]) <= 9).all()
    assert all(len(set(row)) == 9 for row in out.tolist())
    # j = min(8, floor(9 u)): u = 0 is j = 0 and u = 1 - 2**-53 is j = 8.
    edges = substitute_digit(column, [low, low], [0.0, 1 - 2**-53]).tolist()
    assert edges == [int(out[0, 0]), int(out[0, 8])]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_form_index_gives_equal_shares_on_a_fine_grid(k: int) -> None:
    grid = (np.arange(6_000) + 0.5) / 6_000
    index = form_index(grid, k)
    assert index.dtype == np.int64
    assert np.bincount(index, minlength=k).tolist() == [6_000 // k] * k
    assert (np.diff(index) >= 0).all()
    assert form_index([0.0, 1 - 2**-53], k).tolist() == [0, k - 1]


def test_the_minimum_of_the_form_index_never_binds() -> None:
    u = 1 - 2**-53
    assert all(math.floor(k * u) == k - 1 for k in range(1, 84))
    assert all(form_index([u], k).tolist() == [k - 1] for k in range(1, 84))


def test_no_op_defaults_are_selected_but_not_changed() -> None:
    n, seed = 2_000, 3
    x = frame(n, bonus_malus=100, vehicle_age=0)
    result = observe(
        x,
        np.full(n, 365),
        np.zeros(n, dtype=np.int64),
        knobs=knobs(0, error_rate=1.0),
        seed=seed,
    )
    assert result is not None
    stats = result.statistics
    assert stats.errors is not None
    assert stats.selected_cells == dict.fromkeys(ERROR_COLUMNS[:9], n)
    changed = stats.errors.changed_cells

    form = form_index(children(seed, n, "errors", "bonus_malus")[1], 2)
    bonus_malus = result.X["bonus_malus"].to_numpy()
    assert (bonus_malus[form == 1] == 100).all()
    assert (bonus_malus[form == 0] != 100).all()
    assert changed["bonus_malus"] == {"substitution": int(np.sum(form == 0)), "default": 0}

    form = form_index(children(seed, n, "errors", "vehicle_age")[1], 3)
    vehicle_age = result.X["vehicle_age"].to_numpy()
    assert (vehicle_age[form == 1] == 0).all()
    assert (vehicle_age[form == 2] == 99).all()
    assert changed["vehicle_age"] == {
        "substitution": int(np.sum(form == 0)),
        "default": 0,
        "sentinel": int(np.sum(form == 2)),
    }
    assert min(np.bincount(form)) > 500  # every form occurs: the check is not vacuous

    form = form_index(children(seed, n, "errors", "driver_age")[1], 2)
    assert (result.X["driver_age"].to_numpy()[form == 1] == 99).all()
    assert sum(changed["driver_age"].values()) == n  # a sentinel never equals a clean value


def test_unit_divides_the_clean_density_by_100(clean: Clean) -> None:
    x = clean[0]
    density = observed(clean, error_rate=1.0).X["density"].to_numpy()
    np.testing.assert_array_equal(density, x["density"].to_numpy() / 100.0)
    assert density.min() >= 0.01
    assert density.max() <= 300.0
    extremes = frame(2, density=[1.0, 30_000.0], area=["A", "F"])
    result = observe(extremes, [365, 365], [0, 0], knobs=knobs(0, error_rate=1.0), seed=0)
    assert result is not None
    assert result.X["density"].tolist() == [0.01, 300.0]


def test_wrong_level_keeps_the_dtype_and_is_never_a_no_op(clean: Clean) -> None:
    x = clean[0]
    result = observed(clean, error_rate=1.0)
    for column in ("vehicle_brand", "fuel", "region", "vehicle_model", "postcode"):
        before, after = x[column], result.X[column]
        assert after.dtype == before.dtype
        assert list(after.cat.categories) == list(before.cat.categories)
        assert after.cat.ordered == before.cat.ordered
        levels = len(before.cat.categories)
        step = (raw(after) - raw(before)) % levels
        assert set(np.unique(step).tolist()) == {1, levels - 1}
    fuel = raw(result.X["fuel"])
    assert set(fuel[raw(x["fuel"]) == 0].tolist()) == {1, 2}  # both other levels of petrol


def test_wrong_level_keeps_an_ordered_flag() -> None:
    # No eligible categorical is ordered (area is not eligible), so check the rule directly.
    dtype = pd.CategoricalDtype(["low", "mid", "high"], ordered=True)
    values = pd.Series(pd.Categorical(["low", "mid", "high", "high"], dtype=dtype))
    draws = (np.zeros(4), np.zeros(4), np.array([0.1, 0.9, 0.9, 0.1]))
    column, record = corruption._column_errors("fuel", values, draws, 1.0)
    assert column.dtype == dtype
    assert list(column) == ["high", "high", "low", "mid"]
    assert record.selected == 4
    assert record.changed.tolist() == [0, 1, 2, 3]


def test_shift_level_and_substitute_digit_validate() -> None:
    with pytest.raises(ValueError, match=r"codes must lie in \[0, 2\]"):
        shift_level([3], [0.1], 3)
    with pytest.raises(ValueError, match="n_levels must be at least 2"):
        shift_level([0], [0.1], 1)
    with pytest.raises(ValueError, match="uniforms in"):
        shift_level([0], [1.0], 3)
    with pytest.raises(ValueError, match="has no substitution form"):
        substitute_digit("density", [1], [0.1])
    with pytest.raises(ValueError, match=r"must lie in \[4, 15\]"):
        substitute_digit("vehicle_power", [16], [0.1])
    with pytest.raises(TypeError, match="values must be integers"):
        substitute_digit("vehicle_power", [5.0], [0.1])
    with pytest.raises(ValueError, match="one value per policy"):
        substitute_digit("vehicle_power", [5, 6], [0.1])
    with pytest.raises(TypeError, match="n_forms must be an int"):
        form_index([0.1], 2.0)  # type: ignore[arg-type]


def test_overlap_reaches_each_day_from_1_to_83_and_nothing_else() -> None:
    grid = (np.arange(8_300) + 0.5) / 8_300
    overlap = overlap_days(grid)
    assert np.bincount(overlap, minlength=84).tolist() == [0] + [100] * 83
    assert overlap_days([0.0, 1 - 2**-53]).tolist() == [1, 83]
    uniform = sample_stream(0, "corruption", "probe").random(100_000)
    assert set(overlap_days(uniform).tolist()) == set(range(1, 84))


def test_full_term_is_a_no_op_on_a_full_year() -> None:
    n = 1_000
    grid = np.arange(n) / n
    recorded, artefact = recorded_days(np.full(n, 365), np.zeros(n), grid, grid, rate=1.0)
    assert (recorded[artefact == 0] == 365).all()
    assert set(artefact.tolist()) == {0, 1}
    assert (recorded[artefact == 1] > 365).all()
    result = observe(
        frame(n),
        np.full(n, 365),
        np.zeros(n, dtype=np.int64),
        knobs=knobs(0, exposure_error_rate=1.0),
        seed=2,
    )
    assert result is not None
    stats = result.statistics
    assert stats.exposure is not None
    assert stats.selected_artefacts == n
    assert stats.exposure.full_term == 0  # selected, but no change
    assert stats.exposure.overlap == int(np.count_nonzero(result.days != 365)) > 0


def test_recorded_days_validate() -> None:
    with pytest.raises(ValueError, match="days must be integers from 1 to 365"):
        recorded_days([366], [0.1], [0.1], [0.1], rate=0.5)
    with pytest.raises(ValueError, match="one value per policy"):
        recorded_days([30, 40], [0.1], [0.1, 0.2], [0.1, 0.2], rate=0.5)
    with pytest.raises(ValueError, match=r"rate must be in \[0, 1\]"):
        recorded_days([30], [0.1], [0.1], [0.1], rate=1.5)
    with pytest.raises(TypeError, match="rate must be a real number"):
        recorded_days([30], [0.1], [0.1], [0.1], rate=True)


# --- the observed records ---------------------------------------------------------------


def test_recorded_days_enlarge_the_clean_days(clean: Clean) -> None:
    _, days, _ = clean
    result = observed(clean, exposure_error_rate=1.0)
    assert (result.days >= days).all()
    assert result.days.min() >= 1
    assert result.days.max() <= MAX_RECORDED_DAYS
    assert (result.exposure > 0.0).all()
    assert (result.exposure <= 448 / 365).all()
    assert result.days.max() > 365  # some recorded exposures exceed 1
    np.testing.assert_array_equal(timeline.days_at_risk(result.exposure), result.days)


def test_recorded_days_are_recovered_from_every_recorded_exposure() -> None:
    # Spec §13.5: max(1, floor(365 e + 1/2)) gives D back for every D = 1..448.
    days = np.arange(1, MAX_RECORDED_DAYS + 1)
    np.testing.assert_array_equal(timeline.days_at_risk(days / 365.0), days)


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_the_mask_is_x_isna(clean: Clean, mechanism: str) -> None:
    x, _, start = clean
    result = observed(clean, seed=4, missing_rate=0.2, missing_mechanism=mechanism, error_rate=0.3)
    masks = block_masks(x, start, rate=0.2, mechanism=mechanism, seed=4)
    expected = pd.DataFrame(False, index=x.index, columns=x.columns)
    for block in missing_blocks(x.columns):
        for column in block.columns:
            expected[column] = masks[block.name]
    pd.testing.assert_frame_equal(result.X.isna(), expected)
    assert not result.X[["driver_age", "region"]].isna().any().any()


def test_errors_never_write_a_missing_value(clean: Clean) -> None:
    result = observed(clean, error_rate=1.0, exposure_error_rate=1.0, duplicate_rate=1.0)
    assert not result.X.isna().any().any()


SETTINGS = {
    "errors": {"error_rate": 0.3},
    "exposure": {"exposure_error_rate": 0.3},
    "missing_mcar": {"missing_rate": 0.2},
    "missing_mar": {"missing_rate": 0.2, "missing_mechanism": "MAR"},
    "missing_mnar": {"missing_rate": 0.2, "missing_mechanism": "MNAR"},
    "duplicates": {"duplicate_rate": 0.3},
    "all_four": ALL_FOUR,
}


@pytest.mark.parametrize("overrides", SETTINGS.values(), ids=list(SETTINGS))
def test_records_are_prefix_stable(clean: Clean, overrides: dict[str, Any]) -> None:
    x, days, start = clean
    m = 1_000
    full = observe(x, days, start, knobs=knobs(**overrides), seed=0)
    head = observe(x.iloc[:m], days[:m], start[:m], knobs=knobs(**overrides), seed=0)
    assert full is not None
    assert head is not None
    pd.testing.assert_frame_equal(head.X, full.X.iloc[:m], check_exact=True)
    np.testing.assert_array_equal(head.days, full.days[:m])
    np.testing.assert_array_equal(head.exposure, full.exposure[:m])
    np.testing.assert_array_equal(head.duplicated, full.duplicated[:m])
    head_position, head_id = record_layout(head.duplicated)
    full_position, full_id = record_layout(full.duplicated)
    np.testing.assert_array_equal(head_id, full_id[: head_id.size])
    np.testing.assert_array_equal(head_position, full_position[: head_position.size])


NESTING = {
    "errors": ("error_rate", "MNAR"),
    "exposure": ("exposure_error_rate", "MNAR"),
    "missing_mcar": ("missing_rate", "MCAR"),
    "missing_mar": ("missing_rate", "MAR"),
    "missing_mnar": ("missing_rate", "MNAR"),
    "duplicates": ("duplicate_rate", "MNAR"),
}


@pytest.mark.parametrize("others", [0.0, 0.1], ids=["alone", "with_the_others"])
@pytest.mark.parametrize(("knob", "mechanism"), NESTING.values(), ids=list(NESTING))
def test_defects_are_nested_across_their_rate(
    clean: Clean, knob: str, mechanism: str, others: float
) -> None:
    x, days, _ = clean
    base = {**dict.fromkeys(DEFECT_KNOBS, others), "missing_mechanism": mechanism}
    low = observed(clean, seed=8, **{**base, knob: 0.05})
    high = observed(clean, seed=8, **{**base, knob: 0.3})
    if knob == "error_rate":
        assert low.statistics.errors is not None
        assert high.statistics.errors is not None
        for column in error_columns(x.columns):
            changed = differs(low.X[column], x[column])
            assert changed.any()
            assert (changed <= differs(high.X[column], x[column])).all()
            np.testing.assert_array_equal(raw(low.X[column])[changed], raw(high.X[column])[changed])
            assert low.statistics.selected_cells[column] <= high.statistics.selected_cells[column]
    elif knob == "exposure_error_rate":
        changed = low.days != days
        assert changed.any()
        assert (changed <= (high.days != days)).all()
        np.testing.assert_array_equal(low.days[changed], high.days[changed])
    elif knob == "missing_rate":
        low_mask, high_mask = low.X.isna().to_numpy(), high.X.isna().to_numpy()
        assert low_mask.any()
        assert (low_mask <= high_mask).all()
    else:
        assert low.duplicated.any()
        assert (low.duplicated <= high.duplicated).all()
        low_id = record_layout(low.duplicated)[1]
        high_id = record_layout(high.duplicated)[1]
        assert set(low_id.tolist()) <= set(high_id.tolist())


def test_each_defect_does_not_depend_on_the_other_defect_knobs(clean: Clean) -> None:
    x, _, _ = clean
    together = observed(clean, seed=9, **ALL_FOUR)
    errors = observed(clean, seed=9, error_rate=0.1)
    exposure = observed(clean, seed=9, exposure_error_rate=0.1)
    missing = observed(clean, seed=9, missing_rate=0.1, missing_mechanism="MNAR")
    duplicates = observed(clean, seed=9, duplicate_rate=0.1)
    # The masks do not depend on the errors, and the errors show wherever no mask hides them.
    pd.testing.assert_frame_equal(together.X.isna(), missing.X.isna())
    for column in x.columns:
        shown = together.X[column].notna().to_numpy()
        np.testing.assert_array_equal(
            raw(together.X[column])[shown].astype(np.float64),
            raw(errors.X[column])[shown].astype(np.float64),
        )
    assert together.statistics.selected_cells == errors.statistics.selected_cells
    np.testing.assert_array_equal(together.days, exposure.days)
    np.testing.assert_array_equal(together.exposure, exposure.exposure)
    assert together.statistics.exposure == exposure.statistics.exposure
    assert together.statistics.selected_artefacts == exposure.statistics.selected_artefacts
    np.testing.assert_array_equal(together.duplicated, duplicates.duplicated)
    assert together.statistics.missing == missing.statistics.missing
    # Days, copies and features of the single-defect runs keep the clean values elsewhere.
    np.testing.assert_array_equal(errors.days, clean[1])
    assert not errors.duplicated.any()
    assert not exposure.X.isna().any().any()


def test_existing_columns_do_not_depend_on_hc_or_noise_columns(clean: Clean) -> None:
    x, days, start = clean
    base = x[list(FEATURES)]
    full = observe(x, days, start, knobs=knobs(**ALL_FOUR), seed=0)
    reduced = observe(base, days, start, knobs=knobs(**ALL_FOUR), seed=0)
    assert full is not None
    assert reduced is not None
    pd.testing.assert_frame_equal(full.X[list(FEATURES)], reduced.X, check_exact=True)
    np.testing.assert_array_equal(full.days, reduced.days)
    np.testing.assert_array_equal(full.duplicated, reduced.duplicated)


def test_observed_records_do_not_depend_on_frailty_claims_or_dgp_seed() -> None:
    # The structural oracle-safety check of spec §13.3 in its standalone form: the inputs of
    # observe do not depend on the frailty, the claims, the severity or the world, so neither
    # do the observed records (the make_task version belongs to the integration).
    defects = {**ALL_FOUR, "missing_mechanism": "MAR"}
    first = insbench.make_task(3, n_policies=2_000, dgp_seed=0, seed=0)
    other = {
        "frailty_var": 0.8,
        "target_freq": 0.2,
        "target_sev": 3_000.0,
        "severity_family": "lognormal",
        "tail_prob": 0.1,
    }
    second = insbench.make_task(3, n_policies=2_000, dgp_seed=1, seed=0, overrides=other)
    assert not np.array_equal(first.data.claim_count, second.data.claim_count)
    results = []
    for task, overrides in ((first, defects), (second, {**defects, **other})):
        data = task.data
        result = observe(
            data.X,
            timeline.days_at_risk(data.exposure),
            timeline.days_from_dates(data.start_date),
            knobs=knobs(**overrides),
            seed=0,
        )
        assert result is not None
        results.append(result)
    assert_same_records(*results)
    assert results[0].statistics == results[1].statistics


def test_rates_lie_within_four_standard_errors_of_the_knob() -> None:
    # Each count is exactly Binomial(n, 0.1): one independent uniform per policy and cell
    # compared with the rate (spec §13.2). With n = 200,000 the standard error of a share is
    # sqrt(0.1 * 0.9 / n) = 0.00067; 4 SE (D-047) has a false-alarm probability of 6e-5 per
    # check, below 1e-3 for the 13 checks, and the seeds are fixed, so the test is
    # deterministic.
    n, rate = 200_000, 0.1
    data = insbench.make_task(3, n_policies=n, dgp_seed=0, seed=0).data
    result = observe(
        data.X,
        timeline.days_at_risk(data.exposure),
        timeline.days_from_dates(data.start_date),
        knobs=knobs(error_rate=rate, duplicate_rate=rate, exposure_error_rate=rate),
        seed=0,
    )
    assert result is not None
    tolerance = 4 * math.sqrt(rate * (1 - rate) / n)
    stats = result.statistics
    assert list(stats.selected_cells) == list(ERROR_COLUMNS)
    shares = {f"cell {c}": k / n for c, k in stats.selected_cells.items()}
    shares["copies"] = stats.n_copies / n
    shares["artefacts"] = stats.selected_artefacts / n
    for name, share in shares.items():
        assert abs(share - rate) <= tolerance, (name, share)


def test_observe_is_deterministic_and_depends_on_the_seed(clean: Clean) -> None:
    first = observed(clean, seed=11, **ALL_FOUR)
    again = observed(clean, seed=11, **ALL_FOUR)
    assert_same_records(first, again)
    assert first.statistics == again.statistics
    other = observed(clean, seed=12, **ALL_FOUR)
    assert not np.array_equal(first.duplicated, other.duplicated)
    assert not first.X.isna().equals(other.X.isna())


@pytest.mark.parametrize("missing_rate", [0.0, 0.2])
def test_the_schema_is_kept(clean: Clean, missing_rate: float) -> None:
    x = clean[0]
    result = observed(
        clean,
        missing_rate=missing_rate,
        error_rate=0.3,
        duplicate_rate=0.1,
        exposure_error_rate=0.1,
    )
    assert list(result.X.columns) == list(x.columns)
    assert result.X.index.equals(x.index)
    dtypes = missing_dtypes(x.columns, missing_rate)
    for column in x.columns:
        before, after = x[column].dtype, result.X[column].dtype
        if isinstance(before, pd.CategoricalDtype):
            assert after == before  # categories, their order and the ordered flag
        elif column in dtypes:
            assert str(after) == dtypes[column]
        else:
            assert after == before  # driver_age stays int64
    # Every observed value lies in the table of spec §13.4.
    allowed = {
        "driver_age": (18, 90, {99}),
        "licence_years": (0, 72, set()),
        "bonus_malus": (50, 230, set()),
        "vehicle_age": (0, 30, {99}),
        "vehicle_power": (4, 15, set()),
    }
    for column, (low, high, extra) in allowed.items():
        values = result.X[column].dropna().to_numpy()
        assert (values == np.round(values)).all()
        outside = values[(values < low) | (values > high)]
        assert set(outside.tolist()) <= extra
    density = result.X["density"].dropna().to_numpy()
    assert density.min() >= 0.01
    assert density.max() <= 30_000.0
    assert density.min() < 1.0


def test_observed_x_is_a_shallow_copy_that_replaces_only_changed_columns(clean: Clean) -> None:
    x, days, start = clean
    before = x.copy(deep=True)
    result = observe(x, days, start, knobs=knobs(error_rate=0.3, exposure_error_rate=0.1), seed=0)
    assert result is not None
    assert result.X is not x
    for column in ("aux_01", "aux_10"):  # not eligible for errors: the clean column itself
        assert np.shares_memory(result.X[column].to_numpy(), x[column].to_numpy())
    assert np.shares_memory(result.X["area"].array.codes, x["area"].array.codes)
    assert not np.shares_memory(result.X["density"].to_numpy(), x["density"].to_numpy())
    pd.testing.assert_frame_equal(x, before)  # the clean X is not modified
    for array in (result.days, result.exposure, result.duplicated):
        assert not array.flags.writeable
    only_exposure = observe(x, days, start, knobs=knobs(exposure_error_rate=0.1), seed=0)
    assert only_exposure is not None
    pd.testing.assert_frame_equal(only_exposure.X, x)
    assert np.shares_memory(only_exposure.X["density"].to_numpy(), x["density"].to_numpy())
    assert result.n_policies == len(x)


# --- statistics (spec §13.3, §13.11) ----------------------------------------------------


def test_statistics_agree_with_the_observed_records(clean: Clean) -> None:
    x, days, _ = clean
    n = len(x)
    result = observed(clean, seed=13, **{**ALL_FOUR, "missing_mechanism": "MAR"})
    stats = result.statistics
    assert stats.n_copies == int(np.count_nonzero(result.duplicated))
    assert stats.n_rows == n + stats.n_copies
    assert stats.n_policies == n
    # missing
    assert stats.missing is not None
    eligible = eligible_columns(x.columns)
    isna = result.X.isna()
    assert stats.missing.by_column == {c: int(isna[c].sum()) for c in eligible}
    assert stats.missing.cells == int(isna[list(eligible)].to_numpy().sum())
    assert stats.missing.eligible_cells == n * len(eligible)
    assert stats.missing.rows == int(isna.any(axis=1).sum())
    # errors
    assert stats.errors is not None
    for column in error_columns(x.columns):
        counts = stats.errors.changed_cells[column]
        assert list(counts) == list(SPEC_FORMS[column])
        assert sum(counts.values()) == int(np.count_nonzero(differs(result.X[column], x[column])))
    for column in ("driver_age", "vehicle_age"):  # a substitution never gives 99
        sentinel = result.X[column].to_numpy() == 99
        assert stats.errors.changed_cells[column]["sentinel"] == int(np.count_nonzero(sentinel))
    assert stats.errors.out_of_range == out_of_range(result.X)
    assert (
        stats.errors.out_of_range["driver_age"]
        == stats.errors.changed_cells["driver_age"]["sentinel"]
    )
    assert stats.errors.inconsistent == inconsistencies(result.X)
    assert all(count is not None and count > 0 for count in stats.errors.inconsistent.values())
    # exposure
    assert stats.exposure is not None
    changed = result.days != days
    assert stats.exposure.full_term + stats.exposure.overlap == int(np.count_nonzero(changed))
    assert stats.exposure.full_term > 0
    assert stats.exposure.overlap > 0
    records = np.concatenate((result.exposure, result.exposure[result.duplicated]))
    assert stats.recorded_total_exposure == math.fsum(records.tolist())
    # counts are plain Python integers
    assert type(stats.n_rows) is int
    assert type(stats.selected_artefacts) is int
    assert all(type(v) is int for v in stats.selected_cells.values())


def test_changed_cells_exclude_cells_that_are_later_missing(clean: Clean) -> None:
    alone = observed(clean, seed=14, error_rate=0.3)
    masked = observed(clean, seed=14, error_rate=0.3, missing_rate=0.5)
    assert alone.statistics.errors is not None
    assert masked.statistics.errors is not None
    for column, counts in masked.statistics.errors.changed_cells.items():
        reference = alone.statistics.errors.changed_cells[column]
        assert all(counts[form] <= reference[form] for form in counts)
        if column not in ("driver_age", "region"):  # anchors are never missing
            assert sum(counts.values()) < sum(reference.values())
        else:
            assert counts == reference
    assert masked.statistics.selected_cells == alone.statistics.selected_cells


def test_blocks_are_none_when_their_knob_is_zero(clean: Clean) -> None:
    stats = observed(clean, duplicate_rate=0.1).statistics
    assert stats.missing is None
    assert stats.errors is None
    assert stats.exposure is None
    assert stats.selected_cells == {}
    assert stats.selected_artefacts == 0
    _, days, _ = clean
    assert stats.recorded_total_exposure == math.fsum(
        np.concatenate((days, days[observed(clean, duplicate_rate=0.1).duplicated])) / 365.0
    )


def test_to_dict_has_the_layout_of_spec_13_11(clean: Clean) -> None:
    stats = observed(clean, **ALL_FOUR).statistics
    layout = stats.to_dict(n_claims=321)
    assert list(layout) == [
        "n_rows",
        "n_copies",
        "missing",
        "errors",
        "exposure",
        "recorded_frequency",
    ]
    assert list(layout["missing"]) == ["cell_share", "row_share", "by_column"]
    assert list(layout["errors"]) == ["changed_cells", "out_of_range", "inconsistent"]
    assert list(layout["errors"]["inconsistent"]) == list(INCONSISTENCIES)
    assert list(layout["exposure"]) == ["full_term", "overlap", "recorded_total_exposure"]
    assert stats.missing is not None
    assert layout["missing"]["cell_share"] == stats.missing.cells / stats.missing.eligible_cells
    n = stats.n_policies
    assert layout["missing"]["by_column"] == {c: k / n for c, k in stats.missing.by_column.items()}
    assert layout["recorded_frequency"] == 321 / stats.recorded_total_exposure
    json.dumps(layout, allow_nan=False)  # plain, strict JSON values
    bare = observed(clean, duplicate_rate=0.1).statistics.to_dict(n_claims=0)
    assert bare["missing"] is None
    assert bare["errors"] is None
    assert bare["exposure"] is None


def test_counts_dataclasses_are_frozen() -> None:
    counts = ExposureCounts(full_term=1, overlap=2)
    with pytest.raises(AttributeError):
        counts.overlap = 3  # type: ignore[misc]
    missing = MissingCounts(cells=1, eligible_cells=2, rows=1, by_column={"fuel": 1})
    errors = ErrorCounts(changed_cells={}, out_of_range={}, inconsistent={})
    stats = ObservedStatistics(
        n_rows=1,
        n_copies=0,
        missing=missing,
        errors=errors,
        exposure=counts,
        recorded_total_exposure=1.0,
        selected_cells={},
        selected_artefacts=0,
    )
    assert stats.n_policies == 1


# --- inconsistencies and out-of-range values ---------------------------------------------


def test_clean_features_have_no_inconsistency_and_no_out_of_range_value(clean: Clean) -> None:
    x = clean[0]
    assert inconsistencies(x) == dict.fromkeys(INCONSISTENCIES, 0)
    assert out_of_range(x) == dict.fromkeys(NUMERIC_FEATURES, 0)
    base = inconsistencies(x[list(FEATURES)])
    assert base["model_outside_brand"] is None
    assert base["postcode_outside_region"] is None


def test_inconsistencies_use_the_catalogue_and_the_postcode_table(clean: Clean) -> None:
    x = clean[0]
    # corruption reads the regions of postcode_table through its cached geometry.
    table = postcode_table(2_000)
    np.testing.assert_array_equal(raw(table["region"]), geometry(2_000).region)
    y = x.iloc[:10].copy()
    catalogue = vehicle_model_catalogue(400)
    brand = raw(y["vehicle_brand"])
    models = raw(y["vehicle_model"]).copy()
    models[0] = int(np.flatnonzero(catalogue.brand_codes != brand[0])[0])
    models[2] = -1  # a missing model is never inconsistent
    y["vehicle_model"] = pd.Categorical.from_codes(models, dtype=x["vehicle_model"].dtype)
    region = raw(y["region"])
    postcodes = raw(y["postcode"]).copy()
    postcodes[1] = int(np.flatnonzero(geometry(2_000).region != region[1])[0])
    y["postcode"] = pd.Categorical.from_codes(postcodes, dtype=x["postcode"].dtype)
    licence = y["licence_years"].to_numpy(dtype=np.float64)
    licence[3] = y["driver_age"].iloc[3] - 17.0  # one year too many
    licence[4] = np.nan
    y["licence_years"] = licence
    density = y["density"].to_numpy().copy()
    density[5] = density[5] / 100.0 if density[5] >= 100.0 else density[5] * 100.0
    y["density"] = density
    assert inconsistencies(y) == {
        "licence_above_age": 1,
        "area_vs_density": 1,
        "model_outside_brand": 1,
        "postcode_outside_region": 1,
    }


# --- record layout ---------------------------------------------------------------------


def test_record_layout_places_each_copy_after_its_original(monkeypatch: pytest.MonkeyPatch) -> None:
    flags = np.array([True, False, False, True, True])
    position, policy_id = record_layout(flags)
    assert position.tolist() == [0, 0, 1, 2, 3, 3, 4, 4]
    assert policy_id.tolist() == [1, 10**9 + 1, 2, 3, 4, 10**9 + 4, 5, 10**9 + 5]
    assert position.dtype == np.int64
    assert policy_id.dtype == np.int64
    empty_position, empty_id = record_layout(np.zeros(3, dtype=bool))
    assert empty_id.tolist() == [1, 2, 3]
    assert empty_position.tolist() == [0, 1, 2]
    with pytest.raises(TypeError, match="duplicated must be a bool array"):
        record_layout([0, 1])
    monkeypatch.setattr(corruption, "COPY_ID_OFFSET", 5)
    with pytest.raises(ValueError, match="fewer than 5 policies"):
        record_layout(flags)
    assert record_layout(np.zeros(5, dtype=bool))[1].tolist() == [1, 2, 3, 4, 5]


# --- validation --------------------------------------------------------------------------


def _bad_inputs(x: pd.DataFrame, days: np.ndarray, start: np.ndarray) -> list[Any]:
    y = x.iloc[:5].copy()
    d, k = days[:5], start[:5]
    nan_density = y.assign(density=[np.nan, *y["density"].iloc[1:]])
    fuel = pd.Categorical(["petrol"] * 5, categories=["petrol", "diesel"])
    return [
        (([1], d, k), TypeError, "X must be a pandas DataFrame"),
        ((y.drop(columns="region"), d, k), ValueError, "lacks the base features"),
        ((y.assign(foo=1.0), d, k), ValueError, "neither an anchor"),
        ((nan_density, d, k), ValueError, r"X\['density'\] has a missing value"),
        ((y.assign(bonus_malus=y["bonus_malus"] * 1.0), d, k), TypeError, "must be int64"),
        ((y.assign(bonus_malus=231), d, k), ValueError, r"must lie in \[50, 230\]"),
        ((y.assign(bonus_malus=52), d, k), ValueError, "not a level of the bonus-malus scale"),
        ((y.assign(fuel=fuel), d, k), ValueError, "must have the clean categories"),
        ((y.assign(density=0.5), d, k), ValueError, r"X\['density'\] must lie in"),
        ((y.assign(aux_01=np.inf), d, k), ValueError, r"X\['aux_01'\] must be finite"),
        ((y.assign(vehicle_model="x"), d, k), TypeError, "must be categorical"),
        ((y, d * 1.0, k), TypeError, "days must be an array of integers"),
        ((y, d[:4], k), ValueError, r"days must have shape \(5,\)"),
        ((y, np.full(5, 366), k), ValueError, "days must be integers from 1 to 365"),
        ((y, d, np.full(5, 1826)), ValueError, "start_day must be integers from 0 to 1825"),
    ]


def test_observe_validates_its_inputs_before_any_stream(clean: Clean, streams: StreamLog) -> None:
    x, days, start = clean
    every = knobs(**ALL_FOUR)
    for arguments, error, message in _bad_inputs(x, days, start):
        with pytest.raises(error, match=message):
            observe(*arguments, knobs=every, seed=0)
    with pytest.raises(TypeError, match=r"knobs must be an insbench\.config\.Knobs"):
        observe(x, days, start, knobs=dict(ALL_FOUR), seed=0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="seed must be an int"):
        observe(x, days, start, knobs=every, seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed must be in"):
        observe(x, days, start, knobs=every, seed=-1)
    assert streams.names == []
    assert streams.generators == 0


def test_validation_holds_without_defects(clean: Clean) -> None:
    # The arguments are checked whatever the knobs, so a bad call never passes silently.
    x, _days, start = clean
    with pytest.raises(ValueError, match="days must be integers from 1 to 365"):
        observe(x, np.zeros(len(x), dtype=np.int64), start, knobs=knobs(), seed=0)
