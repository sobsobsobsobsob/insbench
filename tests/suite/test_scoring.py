"""Scores of submissions: the number per task and the cell aggregates (spec §14.8.1-§14.8.3).

Package SUBMIT. `task_score` is compared with ``Report.score`` of ``Task.evaluate``,
``Task.evaluate_severity`` and ``Task.evaluate_pure_premium`` on the open tasks of
``suite-tiny`` at levels 0-4 (``L4T`` included), with the truth tables of
`insbench.suite._build.scoring_table` (interface C2). The aggregation, the floor, the
rounding and the keys of `score_submission` are checked on small synthetic truth tables of a
fictitious manifest.
"""

import hashlib
import json
import math
import warnings
from collections.abc import Callable, Iterator
from decimal import ROUND_HALF_EVEN, Decimal
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from insbench import _digest
from insbench.suite._build import build_task, open_task, published_frames, scoring_table
from insbench.suite._definition import get_suite
from insbench.suite._keys import PRACTICE_KEY
from insbench.suite._manifest import Manifest, read_manifest
from insbench.suite._scoring import (
    RULES,
    CellScore,
    Rules,
    cell_score,
    published_scores,
    rounded,
    score_submission,
    task_score,
)
from insbench.suite._submission import (
    AMOUNT_RANGE,
    FREQUENCY_RANGE,
    TARGETS,
    Submission,
    finalize_submission,
    npy_header,
    read_submission,
    write_predictions,
)
from insbench.suite._truth import TruthTable

TINY = "suite-tiny"


def manifest_of(suite: str, tasks: list[tuple[str, str, str, np.ndarray]]) -> Manifest:
    """A manifest with what scoring reads: the task list, test rows and the id digest."""
    entries = []
    for cell, visibility, label, ids in tasks:
        record = {
            "path": f"{label}/test_policies.csv.gz",
            "bytes": None,
            "sha256": None,
            "rows": len(ids),
            "columns": [{"name": "policy_id", "digest": _digest.exact_digest(ids)}],
        }
        entries.append(
            {
                "task": label,
                "cell": cell,
                "visibility": visibility,
                "world_attempt": None,
                "task_commitment": None,
                "task_key": None,
                "files": [record],
            }
        )
    document = {
        "schema": "insbench.suite.manifest/1",
        "suite": suite,
        "status": "complete",
        "tasks": entries,
        "shared": [],
        "archives": [],
    }
    return Manifest(
        suite=suite, status="complete", key_commitment=None, document=MappingProxyType(document)
    )


def npy(values: Any) -> bytes:
    array = np.asarray(values, dtype="<f4")
    return npy_header(array.size) + array.tobytes()


def submission_of(manifest: Manifest, files: dict[str, np.ndarray]) -> Submission:
    """Read a submission of the given prediction files (a valid one)."""
    data = {name: npy(values) for name, values in files.items()}
    document = {
        "schema": 1,
        "suite": manifest.suite,
        "submission_id": "entry",
        "method": "test model",
        "authors": ["A"],
        "team": None,
        "description": "",
        "code_url": None,
        "paper_url": None,
        "track": "open",
        "declarations": {
            "uses_generator_code": False,
            "uses_other_worlds": False,
            "uses_open_truth": False,
            "uses_external_data": False,
            "per_task_manual_tuning": False,
            "derived_from": [],
        },
        "licence": "CC0-1.0",
        "packed_with": "1.0.0",
        "files": {
            name: {"sha256": hashlib.sha256(raw).hexdigest(), "n": (len(raw) - 128) // 4}
            for name, raw in data.items()
        },
    }
    data["submission.json"] = json.dumps(document).encode()
    return read_submission(data, manifest, directory_name="entry")


def wiggle(values: np.ndarray, amplitude: float, phase: float = 0.0) -> np.ndarray:
    """A deterministic multiplicative distortion of a truth: a model that is close to it."""
    return values * np.exp(amplitude * np.sin(1.7 * np.arange(values.size) + phase))


# --- the number per task against Task.evaluate* ------------------------------------------


@pytest.fixture(scope="module")
def tiny_open() -> dict[str, tuple[Any, Any, TruthTable]]:
    """Every open task of suite-tiny: (task, test part, scoring table)."""
    out = {}
    for spec in get_suite(TINY).select(visibility="open"):
        task = open_task(spec.task, suite=TINY)
        _, test = task.split(spec.split_kind, float(spec.test_size))
        out[spec.task] = (task, test, scoring_table(task, test, None))
    return out


TINY_OPEN = ("L0-O01", "L1-O01", "L2-O01", "L3-O01", "L4-O01", "L4T-O01")


def report_score(task: Any, test: Any, target: str, pred: np.ndarray, power: float = 1.5) -> float:
    if target == "frequency":
        return float(task.evaluate(pred, on=test).score)
    if target == "severity":
        return float(task.evaluate_severity(pred, on=test).score)
    return float(task.evaluate_pure_premium(pred, on=test, power=power).score)


TRUTH_COLUMN = {"frequency": "lambda_true", "severity": "mu_true", "pure_premium": "pp_true"}


def test_tiny_open_tasks_are_the_six_cells():
    labels = tuple(spec.task for spec in get_suite(TINY).select(visibility="open"))
    assert labels == TINY_OPEN
    levels = {spec.task: spec.level for spec in get_suite(TINY).select(visibility="open")}
    assert sorted(set(levels.values())) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("label", TINY_OPEN)
@pytest.mark.parametrize("target", TARGETS)
def test_task_score_equals_report_score(tiny_open, label, target):
    task, test, table = tiny_open[label]
    np.testing.assert_array_equal(table.policy_id, test.policy_id)  # the published order
    truth = getattr(table, TRUTH_COLUMN[target])
    candidates = [
        wiggle(truth, 0.3),
        wiggle(truth, 1.5, phase=0.4),
        np.full(truth.size, float(np.median(truth)) * 2.0),
        truth[::-1].copy(),
    ]
    for prediction in candidates:
        stored = prediction.astype("<f4").astype(np.float64)  # what a file holds
        expected = report_score(task, test, target, stored)
        assert abs(task_score(stored, table, target) - expected) <= 1e-12
    assert task_score(truth, table, target) == 1.0  # the truth scores 1


@pytest.mark.parametrize("label", ["L2-O01", "L4-O01"])
@pytest.mark.parametrize("power", [1.2, 1.5, 1.8])
def test_task_score_power_of_the_pure_premium(tiny_open, label, power):
    task, test, table = tiny_open[label]
    prediction = wiggle(table.pp_true, 0.5)
    expected = report_score(task, test, "pure_premium", prediction, power)
    assert abs(task_score(prediction, table, "pure_premium", power=power) - expected) <= 1e-12


def test_best_constant_scores_zero():
    table = synthetic_table(50, seed=3)
    exposure, lam = table.exposure, table.lambda_true
    constant = float(np.sum(exposure * lam)) / float(np.sum(exposure))
    assert task_score(np.full(50, constant), table, "frequency") == 0.0


# --- validation of task_score ------------------------------------------------------------


def synthetic_table(n: int, seed: int = 0, scale: float = 1.0) -> TruthTable:
    """A positive truth table with distinct values, deterministic in `seed`."""
    k = np.arange(n, dtype=np.float64)
    lam = scale * 0.1 * np.exp(0.5 * np.sin(0.9 * k + seed))
    mu = scale * 2000.0 * np.exp(0.4 * np.cos(1.3 * k + seed))
    return TruthTable(
        policy_id=np.arange(1, n + 1, dtype=np.int64) * 2 + seed,
        exposure=0.25 + 0.75 * (np.sin(2.1 * k + seed) + 1.0) / 2.0,
        lambda_true=lam,
        mu_true=mu,
        pp_true=lam * mu,
    )


@pytest.mark.parametrize(
    ("prediction", "target", "message"),
    [
        (np.full(5, 0.1), "frequency", "the prediction must have one value per row"),
        (np.full((6, 1), 0.1), "frequency", "the prediction must be one-dimensional"),
        (["a"] * 6, "frequency", "the prediction must be an array of real numbers"),
        ([True] * 6, "frequency", "the prediction must be an array of real numbers"),
        ([0.1, 0.1, np.nan, 0.1, 0.1, 0.1], "severity", "the prediction must be finite"),
        ([0.1, 0.1, 0.0, 0.1, 0.1, 0.1], "pure_premium", "the prediction must be positive"),
        (np.full(6, 0.1), "claims", "target must be one of frequency, severity, pure_premium"),
    ],
)
def test_task_score_refuses(prediction, target, message):
    with pytest.raises(ValueError, match=f"^{message}"):
        task_score(prediction, synthetic_table(6), target)


@pytest.mark.parametrize("power", [1.0, 2.0, 0.5, math.nan, "1.5", True])
def test_task_score_power(power):
    table = synthetic_table(6)
    with pytest.raises(ValueError, match=r"^power must be a real number in \(1, 2\)$"):
        task_score(np.full(6, 100.0), table, "pure_premium", power=power)
    task_score(np.full(6, 0.1), table, "frequency", power=power)  # read for pure_premium only


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"exposure": np.zeros(6)}, "truth table: exposure must be finite and positive"),
        ({"mu_true": np.full(6, np.inf)}, "truth table: mu_true must be finite and positive"),
        ({"pp_true": np.ones(5)}, "truth table: the five arrays must have equal lengths"),
        ({"lambda_true": np.ones((6, 1))}, "truth table: lambda_true must be one-dimensional"),
        ({"exposure": np.ones(6, dtype=np.int64)}, "truth table: exposure must be a float array"),
    ],
)
def test_task_score_refuses_bad_truth(change, message):
    table = synthetic_table(6)._replace(**change)
    with pytest.raises(ValueError, match=f"^{message}$"):
        task_score(np.full(6, 0.1), table, "frequency")
    with pytest.raises(TypeError):
        task_score(np.full(6, 0.1), tuple(synthetic_table(6)), "frequency")  # type: ignore[arg-type]


def test_constant_truth_gives_nan():
    table = synthetic_table(6)._replace(lambda_true=np.full(6, 0.1))
    assert math.isnan(task_score(np.full(6, 0.2), table, "frequency"))


@pytest.mark.parametrize("target", TARGETS)
def test_constant_truth_gives_nan_whatever_the_weights(target):
    """The best constant is clipped to the range of the truth: Excess(c*) is exactly 0."""
    value = {"frequency": 0.1, "severity": 1234.567, "pure_premium": 123.4567}[target]
    left_the_range = 0
    for seed in range(20):
        table = synthetic_table(31, seed)._replace(**{TRUTH_COLUMN[target]: np.full(31, value)})
        weight = table.exposure * (table.lambda_true if target == "severity" else 1.0)
        left_the_range += float(np.sum(weight * value)) / float(np.sum(weight)) != value
        assert math.isnan(task_score(np.full(31, 2.0 * value), table, target))
    assert left_the_range > 0  # without the clip some of these Scores would be finite


DECADES = st.sampled_from([10.0**k for k in range(-12, 13)])
LIMITS = {
    "frequency": [np.float32(FREQUENCY_RANGE[0]), np.float32(FREQUENCY_RANGE[1]), 0.1],
    "severity": [np.float32(AMOUNT_RANGE[0]), np.float32(AMOUNT_RANGE[1]), 1000.0],
    "pure_premium": [np.float32(AMOUNT_RANGE[0]), np.float32(AMOUNT_RANGE[1]), 100.0],
}


@settings(max_examples=300, deadline=None)
@given(
    data=st.data(),
    target=st.sampled_from(TARGETS),
    n=st.integers(2, 12),
)
def test_range_limits_against_extreme_truths(data, target, n):
    """Predictions at the format limits against truths from 1e-12 to 1e12: a finite Score.

    Every term is finite in float64, so `task_score` is total on validated input and an E900
    carries no information about the truth (spec §14.8.1). No warning is emitted.
    """
    columns = {
        name: np.array(data.draw(st.lists(DECADES, min_size=n, max_size=n)))
        for name in ("exposure", "lambda_true", "mu_true", "pp_true")
    }
    column = {"frequency": "lambda_true", "severity": "mu_true", "pure_premium": "pp_true"}
    if len(set(columns[column[target]])) < 2:  # a constant truth has no Score (NaN)
        columns[column[target]][0] = columns[column[target]][1] * 10.0
    table = TruthTable(policy_id=np.arange(1, n + 1, dtype=np.int64), **columns)
    choices = st.sampled_from([float(value) for value in LIMITS[target]])
    prediction = np.array(data.draw(st.lists(choices, min_size=n, max_size=n)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        score = task_score(prediction.astype("<f4").astype(np.float64), table, target)
    assert math.isfinite(score)


# --- rounding ----------------------------------------------------------------------------


def test_rounded_equals_round_on_random_floats():
    generator = np.random.default_rng(20271)
    values = np.concatenate(
        [
            generator.uniform(-1.0, 1.0, 40_000),
            generator.normal(0.5, 0.3, 40_000),
            generator.uniform(-1.0, 1.0, 20_000) * 10.0 ** generator.integers(-8, 8, 20_000),
        ]
    )
    assert values.size == 100_000
    for decimals in (2, 4):
        for value in values.tolist():
            assert rounded(value, decimals) == round(value, decimals)


def test_rounded_ties_are_half_even_on_the_exact_binary_value():
    for k in range(-400, 401):
        value = k / 200
        exact = Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        assert rounded(value, 2) == float(exact) == round(value, 2) + 0.0
    assert rounded(0.125, 2) == 0.12  # an exact binary tie: half-even
    assert rounded(0.375, 2) == 0.38
    assert rounded(2.675, 2) == 2.67  # 2.675 is 2.67499999... in binary
    assert rounded(0.5, 0) == 0.0
    assert rounded(1.5, 0) == 2.0


def test_rounded_negative_zero_and_extremes():
    assert math.copysign(1.0, rounded(-0.0, 2)) == 1.0
    assert math.copysign(1.0, rounded(-0.001, 2)) == 1.0
    assert rounded(-6e109, 4) == -6e109
    assert rounded(1.7976931348623157e308, 4) == 1.7976931348623157e308
    assert rounded(5e-324, 4) == 0.0
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            rounded(value, 2)


# --- aggregation per cell ----------------------------------------------------------------


def test_cell_score_hidden():
    scores = [0.91, 0.87, -0.2, 0.95, 0.0, 0.89, 0.9, 0.93, 0.88, 0.86, 0.92, 0.9]
    labels = [f"L2-H{k:02d}" for k in range(1, 13)]
    cell = cell_score(scores, labels, part="hidden")
    floored = [max(score, 0.0) for score in scores]
    mean = math.fsum(floored) / 12
    sd = math.sqrt(math.fsum((score - mean) ** 2 for score in floored) / 11)
    assert cell == CellScore(
        mean=round(mean, 2), sd=round(sd, 2), n_worlds=12, n_floored=1, per_world=None
    )
    assert cell.published() == {
        "mean": round(mean, 2),
        "sd": round(sd, 2),
        "n_worlds": 12,
        "n_floored": 1,
    }


def test_cell_score_open_publishes_unfloored_worlds():
    scores = [0.912345, -0.51, 0.87655]
    labels = ["L4T-O01", "L4T-O02", "L4T-O03"]
    cell = cell_score(scores, labels, part="open")
    assert cell.n_floored == 1
    assert dict(cell.per_world) == {"L4T-O01": 0.9123, "L4T-O02": -0.51, "L4T-O03": 0.8766}
    assert list(cell.per_world) == labels
    assert cell.mean == round(math.fsum([0.912345, 0.0, 0.87655]) / 3, 4)
    assert set(cell.published()) == {"mean", "sd", "n_worlds", "n_floored", "per_world"}
    assert isinstance(cell.published()["per_world"], dict)


def test_cell_score_floor_is_a_rule():
    rules = Rules(version="test-r1", floor=-0.5, hidden_decimals=3)
    cell = cell_score([-1.0, -0.4, 0.2], ["a", "b", "c"], part="hidden", rules=rules)
    assert cell.n_floored == 1
    assert cell.mean == round((-0.5 - 0.4 + 0.2) / 3, 3)


def test_cell_score_of_one_world_has_spread_zero():
    cell = cell_score([0.75], ["L0-H01"], part="hidden")
    assert (cell.mean, cell.sd, cell.n_worlds, cell.n_floored) == (0.75, 0.0, 1, 0)


def test_cell_score_spread_is_taken_from_the_unrounded_mean():
    """Equal Scores have spread 0; around the rounded mean 0.5 it would be 0.0051, so 0.01."""
    cell = cell_score([0.5049] * 12, [f"L0-H{k:02d}" for k in range(1, 13)], part="hidden")
    assert (cell.mean, cell.sd) == (0.5, 0.0)


def test_cell_score_mean_of_floored_and_negative_zero():
    cell = cell_score([-0.3, -0.0, -1e-9], ["a", "b", "c"], part="hidden")
    assert (cell.mean, cell.sd, cell.n_floored) == (0.0, 0.0, 2)
    assert math.copysign(1.0, cell.mean) == 1.0


@pytest.mark.parametrize(
    ("scores", "labels", "part", "message"),
    [
        ([], [], "hidden", "a cell needs one Score per task label"),
        ([0.5], ["a", "b"], "hidden", "a cell needs one Score per task label"),
        ([0.5, math.nan], ["a", "b"], "hidden", "a task Score is undefined"),
        ([0.5, -math.inf], ["a", "b"], "open", "a task Score is undefined"),
        ([0.5], ["a"], "both", "part must be 'hidden' or 'open'"),
    ],
)
def test_cell_score_refuses(scores, labels, part, message):
    with pytest.raises(ValueError, match=f"^{message}"):
        cell_score(scores, labels, part=part)


def test_rules():
    assert RULES["2027.1-r1"] == Rules()
    assert Rules() == Rules("2027.1-r1", 0.0, 2, 4, 1.5)
    with pytest.raises(TypeError):
        RULES["2027.1-r2"] = Rules()  # type: ignore[index]
    for bad in (
        {"floor": math.nan},
        {"hidden_decimals": -1},
        {"open_decimals": 2.0},
        {"pure_premium_power": 2.0},
        {"version": ""},
    ):
        with pytest.raises(ValueError, match=r"^Rules"):
            Rules(**bad)


# --- score_submission --------------------------------------------------------------------

N = 40
CELLS = ("L2", "L4", "L4T")
HIDDEN, OPEN = 3, 2


def synthetic_tasks() -> Iterator[tuple[str, str, str]]:
    for cell in CELLS:
        for world in range(1, OPEN + 1):
            yield cell, "open", f"{cell}-O{world:02d}"
        for world in range(1, HIDDEN + 1):
            yield cell, "hidden", f"{cell}-H{world:02d}"


SYNTHETIC = list(synthetic_tasks())
TABLES = {label: synthetic_table(N, seed=index) for index, (_, _, label) in enumerate(SYNTHETIC)}
MANIFEST = manifest_of(
    "suite-test",
    [(cell, visibility, label, TABLES[label].policy_id) for cell, visibility, label in SYNTHETIC],
)


def model(label: str, target: str, quality: float) -> np.ndarray:
    truth = getattr(TABLES[label], TRUTH_COLUMN[target])
    return wiggle(truth, quality, phase=len(label))


def files_of(cells: list[tuple[str, str, str]], quality: Callable[[str], float]) -> dict:
    return {
        f"{label}.{target}.npy": model(label, target, quality(label))
        for cell, target, part in cells
        for cell_, visibility, label in SYNTHETIC
        if cell_ == cell and visibility == part
    }


def source(label: str) -> TruthTable:
    return TABLES[label]


def expected_cell(
    cell: str,
    target: str,
    part: str,
    quality: Callable[[str], float],
    rules: Rules = RULES["2027.1-r1"],
) -> CellScore:
    labels = [label for cell_, vis, label in SYNTHETIC if cell_ == cell and vis == part]
    scores = [
        task_score(
            model(label, target, quality(label)).astype("<f4").astype(np.float64),
            TABLES[label],
            target,
            power=rules.pure_premium_power,
        )
        for label in labels
    ]
    return cell_score(scores, labels, part=part, rules=rules)


def test_score_submission_keys_are_cell_labels():
    cells = [
        ("L4", "frequency", "hidden"),
        ("L4T", "frequency", "hidden"),
        ("L4T", "frequency", "open"),
        ("L2", "pure_premium", "hidden"),
        ("L4", "severity", "hidden"),
    ]
    quality = {"L4": 0.2, "L4T": 0.6, "L2": 0.4}
    submission = submission_of(MANIFEST, files_of(cells, lambda label: quality[label[:-4]]))
    hidden = score_submission(submission, MANIFEST, source, part="hidden")
    assert list(hidden) == ["frequency", "severity", "pure_premium"]
    assert list(hidden["frequency"]) == ["L4", "L4T"]
    assert list(hidden["severity"]) == ["L4"]
    assert list(hidden["pure_premium"]) == ["L2"]
    assert hidden["frequency"]["L4"] != hidden["frequency"]["L4T"]  # two cells, not one level
    for target, cells_ in hidden.items():
        for cell, score in cells_.items():
            assert score == expected_cell(cell, target, "hidden", lambda lb: quality[lb[:-4]])
            assert score.per_world is None
            assert score.n_worlds == HIDDEN
    opened = score_submission(submission, MANIFEST, source, part="open")
    assert list(opened) == ["frequency"]
    assert list(opened["frequency"]) == ["L4T"]
    assert list(opened["frequency"]["L4T"].per_world) == ["L4T-O01", "L4T-O02"]


def test_score_submission_floor_and_published_fields():
    def quality(label: str) -> float:
        return 6.0 if label == "L2-H02" else 0.3  # one world far worse than the best constant

    cells = [("L2", "frequency", "hidden"), ("L2", "frequency", "open")]
    submission = submission_of(MANIFEST, files_of(cells, quality))
    hidden = score_submission(submission, MANIFEST, source, part="hidden")
    cell = hidden["frequency"]["L2"]
    worst = task_score(
        model("L2-H02", "frequency", 6.0).astype("<f4").astype(np.float64),
        TABLES["L2-H02"],
        "frequency",
    )
    assert worst < 0.0
    assert cell.n_floored == 1
    assert cell == expected_cell("L2", "frequency", "hidden", quality)
    assert published_scores(hidden) == {
        "frequency": {"L2": {"mean": cell.mean, "sd": cell.sd, "n_worlds": 3, "n_floored": 1}}
    }
    for value in (cell.mean, cell.sd):
        assert value == round(value, 2)
    opened = published_scores(score_submission(submission, MANIFEST, source, part="open"))
    assert set(opened["frequency"]["L2"]) == {"mean", "sd", "n_worlds", "n_floored", "per_world"}


def test_score_submission_of_the_truth():
    files = {
        f"{label}.{target}.npy": getattr(TABLES[label], TRUTH_COLUMN[target])
        for _, visibility, label in SYNTHETIC
        for target in TARGETS
        if visibility == "hidden"
    }
    hidden = score_submission(submission_of(MANIFEST, files), MANIFEST, source, part="hidden")
    for cells_ in hidden.values():
        for cell in cells_.values():
            # float32 truth: Scores just below 1, published as 1.0 with spread 0.0
            assert (cell.mean, cell.sd, cell.n_floored) == (1.0, 0.0, 0)


def test_score_submission_rules():
    cells = [("L4", "pure_premium", "hidden")]
    submission = submission_of(MANIFEST, files_of(cells, lambda label: 0.5))
    rules = Rules(version="test-r1", hidden_decimals=4, pure_premium_power=1.3)
    cell = score_submission(submission, MANIFEST, source, part="hidden", rules=rules)
    assert cell["pure_premium"]["L4"] == expected_cell(
        "L4", "pure_premium", "hidden", lambda label: 0.5, rules
    )


def test_score_submission_refuses():
    cells = [("L2", "frequency", "hidden")]
    submission = submission_of(MANIFEST, files_of(cells, lambda label: 0.3))

    def short(label: str) -> TruthTable:
        table = TABLES[label]
        return TruthTable(*(np.asarray(array)[:-1] for array in table))

    def constant(label: str) -> TruthTable:
        return TABLES[label]._replace(lambda_true=np.full(N, 0.1))

    def reversed_(label: str) -> TruthTable:
        return TruthTable(*(np.asarray(array)[::-1].copy() for array in TABLES[label]))

    def other_task(label: str) -> TruthTable:  # as long as the right one, ascending ids
        table = source(label)
        return table._replace(policy_id=table.policy_id + 1)

    def broken(label: str) -> TruthTable:
        raise RuntimeError("no truth")

    with pytest.raises(ValueError, match=r"^the truth table of L2-H01 does not fit the file "):
        score_submission(submission, MANIFEST, short, part="hidden")
    with pytest.raises(ValueError, match=r"^a task Score is undefined$"):
        score_submission(submission, MANIFEST, constant, part="hidden")
    with pytest.raises(ValueError, match=r"^the truth table of L2-H01 is not in ascending"):
        score_submission(submission, MANIFEST, reversed_, part="hidden")
    with pytest.raises(ValueError, match=r"^the truth table of L2-H01 is that of other policies$"):
        score_submission(submission, MANIFEST, other_task, part="hidden")
    with pytest.raises(RuntimeError, match="no truth"):  # the caller maps it to E900
        score_submission(submission, MANIFEST, broken, part="hidden")
    with pytest.raises(ValueError, match=r"^part must be"):
        score_submission(submission, MANIFEST, source, part="all")  # type: ignore[arg-type]
    other = manifest_of("suite-other", [])
    with pytest.raises(ValueError, match="different suites"):
        score_submission(submission, other, source, part="hidden")


def test_absent_cells_are_absent():
    submission = submission_of(MANIFEST, files_of([("L4", "severity", "hidden")], lambda _: 0.3))
    assert score_submission(submission, MANIFEST, source, part="open") == {}
    assert list(score_submission(submission, MANIFEST, source, part="hidden")) == ["severity"]


def test_messages_do_not_depend_on_the_truth():
    """Every message of the scoring path is the same under two different truths."""
    submission = submission_of(MANIFEST, files_of([("L2", "frequency", "hidden")], lambda _: 0.3))
    other = {  # another truth of the same policies: the published ids are public
        label: synthetic_table(N, seed=100 + k, scale=7.0)._replace(policy_id=table.policy_id)
        for k, (label, table) in enumerate(TABLES.items())
    }
    messages = []
    for tables in (TABLES, other):
        found = []
        variants = [
            lambda label, t=tables: TruthTable(*(np.asarray(a)[:-1] for a in t[label])),
            lambda label, t=tables: t[label]._replace(lambda_true=np.full(N, 0.1)),
            lambda label, t=tables: t[label]._replace(mu_true=-t[label].mu_true),
            lambda label, t=tables: TruthTable(*(np.asarray(a)[::-1].copy() for a in t[label])),
        ]
        for truth in variants:
            with pytest.raises(ValueError) as info:  # noqa: PT011 (the text is compared below)
                score_submission(submission, MANIFEST, truth, part="hidden")
            found.append(str(info.value))
        for prediction, target in (
            (np.full(N, np.nan), "frequency"),
            (np.full(N - 1, 0.1), "severity"),
        ):
            with pytest.raises(ValueError) as info:  # noqa: PT011
                task_score(prediction, tables["L2-H01"], target)
            found.append(str(info.value))
        messages.append(found)
    assert messages[0] == messages[1]
    digits = {f"{value:.6g}" for table in TABLES.values() for value in table.lambda_true[:3]}
    for message in messages[0]:
        assert not any(text in message for text in digits)


# --- suite-tiny end to end ---------------------------------------------------------------


def test_open_cells_of_suite_tiny(tiny_open):
    """Open Scores of a submission on suite-tiny equal Task.evaluate*, floored and rounded."""
    definition = get_suite(TINY)
    tasks = []
    for spec in definition.tasks:
        if spec.visibility == "open":
            ids = tiny_open[spec.task][2].policy_id
        else:
            ids = np.arange(1, 401, dtype=np.int64)  # hidden parts are not scored here
        tasks.append((spec.cell, spec.visibility, spec.task, ids))
    manifest = manifest_of(TINY, tasks)
    files = {}
    for spec in definition.tasks:
        for target in TARGETS:
            if spec.visibility == "open":
                truth = getattr(tiny_open[spec.task][2], TRUTH_COLUMN[target])
                files[f"{spec.task}.{target}.npy"] = wiggle(truth, 0.4)
            else:
                files[f"{spec.task}.{target}.npy"] = np.full(400, 0.5)
    submission = submission_of(manifest, files)
    result = score_submission(submission, manifest, lambda label: tiny_open[label][2], part="open")
    assert list(result) == list(TARGETS)
    for target in TARGETS:
        assert list(result[target]) == list(definition.cells)
        for cell in definition.cells:
            label = f"{cell}-O01"
            task, test, _ = tiny_open[label]
            stored = submission.files[f"{label}.{target}.npy"].astype(np.float64)
            score = report_score(task, test, target, stored)
            assert result[target][cell] == CellScore(
                mean=round(max(score, 0.0), 4),
                sd=0.0,
                n_worlds=1,
                n_floored=int(score < 0.0),
                per_world={label: round(score, 4)},
            )


def test_hidden_cell_of_suite_tiny_from_ids_to_score(tmp_path):
    """The whole path of a hidden, relabelled level-4 task with the packaged manifest.

    The participant sees ``test_policies`` only and writes predictions by published id in any
    order; the Score equals ``Task.evaluate*`` on the generated task (public practice key).
    """
    spec = get_suite(TINY).task("L4-H01")
    built = build_task(spec, key=PRACTICE_KEY)
    assert built.published_id is not None
    published = built.published_id[built.test.policy_id - 1]
    frames = published_frames(built.train, built.test, built.published_id, visibility="hidden")
    assert np.array_equal(np.sort(published), frames["test_policies"]["policy_id"])
    assert not np.array_equal(np.sort(published), published)  # the relabelling moves the rows
    truth = built.task.truth(built.test)
    predictions = {
        target: wiggle(truth[TRUTH_COLUMN[target]].to_numpy(), 0.4) for target in TARGETS
    }
    folder = tmp_path / "entry"
    for target, prediction in predictions.items():
        write_predictions(
            folder, spec, target, policy_id=published[::-1], prediction=prediction[::-1]
        )
    finalize_submission(
        folder,
        suite=TINY,
        submission_id="entry",
        method="near the truth",
        authors=["A"],
        track="open",
        declarations={
            "uses_generator_code": True,
            "uses_other_worlds": False,
            "uses_open_truth": False,
            "uses_external_data": False,
            "per_task_manual_tuning": False,
            "derived_from": [],
        },
        licence="CC0-1.0",
    )
    manifest = read_manifest(TINY)
    submission = read_submission(folder, manifest)
    table = scoring_table(built.task, built.test, built.published_id)
    result = score_submission(submission, manifest, lambda _: table, part="hidden")
    for target, prediction in predictions.items():
        stored = prediction.astype("<f4").astype(np.float64)
        expected = report_score(built.task, built.test, target, stored)
        assert expected < 0.99  # far enough from 1 to notice a wrong row order
        array = submission.files[f"L4-H01.{target}.npy"].astype(np.float64)
        assert abs(task_score(array, table, target) - expected) <= 1e-12
        assert list(result[target]) == ["L4"]
        assert result[target]["L4"].mean == round(max(expected, 0.0), 2)
        assert result[target]["L4"].per_world is None
