"""Tests of ``benchmarks/probing.py``: the arithmetic of spec §14.8.7 on made data.

The only tasks built here are the open tasks of ``suite-tiny`` (2,000 policies).
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from insbench.metrics import excess_deviance, score
from insbench.suite import get_suite, open_task
from insbench.suite._build import scoring_table
from insbench.suite._scoring import cell_score, task_score

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.fixture(scope="module")
def pb() -> ModuleType:
    """Load ``benchmarks/probing.py`` by its path, leaving ``os.environ`` as it was."""
    environment = dict(os.environ)
    if str(BENCHMARKS) not in sys.path:
        sys.path.insert(0, str(BENCHMARKS))
    try:
        spec = importlib.util.spec_from_file_location("probing", BENCHMARKS / "probing.py")
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["probing"] = module  # so that its dataclasses find it
        spec.loader.exec_module(module)
        return module
    finally:
        os.environ.clear()
        os.environ.update(environment)


@pytest.fixture
def made() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A truth, exposures and a prediction with Score of about 0.8."""
    rng = np.random.default_rng(5)
    lam = 0.1 * np.exp(0.6 * rng.standard_normal(4000))
    exposure = rng.integers(1, 366, lam.size) / 365
    return lam, exposure, lam * np.exp(0.25 * rng.standard_normal(lam.size))


# --- selection ------------------------------------------------------------------------------


def test_interaction_is_half_the_mean_variance_of_the_differences(pb):
    table = np.random.default_rng(1).normal(0.8, 0.01, (4, 8))
    halves = [
        np.var(table[a] - table[b], ddof=1) / 2 for a, b in itertools.combinations(range(4), 2)
    ]
    found = pb.interaction(table)
    assert found.sd**2 == pytest.approx(np.mean(halves), rel=1e-12)
    assert found.nominal_df == 21
    assert found.low < found.sd < found.high
    assert pb.pair_sds(table) == pytest.approx(np.sqrt(2 * np.array(halves)))


def test_interaction_of_a_known_layout(pb):
    # Two candidates whose difference is 0.02 + 0.01 * (+1, -1, ...): var = 0.0001 * 8 / 7.
    worlds = np.linspace(0.6, 0.9, 8)
    signs = np.array([1, -1] * 4)
    found = pb.interaction([worlds + 0.02 + 0.005 * signs, worlds - 0.005 * signs])
    assert found.sd == pytest.approx(0.01 * math.sqrt(8 / 7 / 2), rel=1e-10)
    assert (found.nominal_df, found.df) == (7, pytest.approx(7.0))
    merit = 0.02**2 / 2 - found.sd**2 / 8
    assert found.merit_sd == pytest.approx(math.sqrt(merit), rel=1e-9)


def test_an_additive_layout_has_no_interaction(pb):
    found = pb.interaction(np.add.outer([0.0, 0.01, 0.05], np.linspace(0.5, 0.9, 8)))
    assert (found.sd, found.low, found.high) == (0.0, 0.0, 0.0)
    assert found.merit_sd == pytest.approx(np.std([0.0, 0.01, 0.05], ddof=1))


def test_the_interval_covers_the_interaction_also_for_candidates_that_move_together(pb):
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(3), 3)  # nine candidates, three independent kinds
    inside = 0
    for _ in range(400):
        table = 0.01 * (rng.standard_normal((3, 8))[groups] + 0.1 * rng.standard_normal((9, 8)))
        found = pb.interaction(table)
        # The mean over pairs of var(d) / 2: 27 of the 36 pairs are of different kinds.
        true = 0.01 * math.sqrt(27 / 36 + 0.01)
        assert found.df < 0.5 * found.nominal_df
        inside += found.low <= true <= found.high
    assert inside / 400 > 0.92


@pytest.mark.parametrize("shape", [(1, 8), (3, 1), (8,)])
def test_interaction_refuses_a_table_without_a_layout(pb, shape):
    with pytest.raises(ValueError, match="at least two candidates and two worlds"):
        pb.interaction(np.zeros(shape))


def test_expected_max(pb):
    assert pb.expected_max(1) == pytest.approx(0.0, abs=1e-9)
    assert pb.expected_max(2) == pytest.approx(1 / math.sqrt(math.pi))
    assert pb.expected_max(3) == pytest.approx(1.5 / math.sqrt(math.pi))
    assert [round(pb.expected_max(k), 3) for k in (12, 90, 1095)] == [1.629, 2.47, 3.267]


def test_resampling_agrees_with_the_bound_for_equal_merits(pb):
    rng = np.random.default_rng(3)
    table = rng.normal(0.0, 0.01, (6, 8))
    table -= table.mean(axis=1, keepdims=True)  # equal merits
    luck, over = pb.resample(table, 6, rng, draws=4000)
    bound = pb.interaction(table).sd / math.sqrt(12) * pb.expected_max(6)
    assert 0.75 * bound < luck < 1.05 * bound  # the 8 worlds have 7/8 of the variance
    assert over == pytest.approx(luck, rel=0.1)  # the open worlds know nothing here
    apart = np.add.outer(np.arange(3.0), np.zeros(8)) + table[:3]
    luck, over = pb.resample(apart, 3, rng, draws=2000)
    assert (abs(luck) < 2e-3, over) == (True, 0.0)  # the best one is plain: nothing to select


def test_the_grid_takes_away_most_of_a_small_gain(pb):
    rng = np.random.default_rng(4)
    assert pb.gain_on_grid(0.0, 90, rng) == 0.0
    wide = pb.gain_on_grid(0.1, 12, rng, draws=20000)
    assert wide == pytest.approx(0.1 * pb.expected_max(12), rel=0.03)
    assert 0.0 < pb.gain_on_grid(0.001, 12, rng) < 0.5 * 0.001 * pb.expected_max(12)


# --- value of exact knowledge ---------------------------------------------------------------


def test_raking_reaches_the_totals_and_gains(pb, made):
    lam, exposure, prediction = made
    rng = np.random.default_rng(6)
    blocks = [rng.integers(0, 7, lam.size), pb.deciles_of(prediction)]
    exact = pb.totals(blocks, exposure, lam)
    raked = pb.rake(prediction, exposure, blocks, exact)
    for found, wanted in zip(pb.totals(blocks, exposure, raked), exact, strict=True):
        assert found == pytest.approx(wanted, rel=1e-9)
    assert score(raked, lam, exposure) > score(prediction, lam, exposure)
    assert pb.log_ratio_sd(raked, exposure, lam, blocks) < 1e-9
    assert pb.log_ratio_sd(2 * lam, exposure, lam, blocks) == pytest.approx(math.log(2))
    assert np.bincount(blocks[1]).tolist() == [400] * 10


def test_the_open_worlds_correct_a_common_error_for_free(pb, made):
    lam, exposure, _ = made
    fitted = 0.8 * lam**1.1  # wrong by a curve that every world of the cell shares
    deciles = [pb.deciles_of(fitted)]
    ratios = np.log(pb.totals(deciles, exposure, lam)[0] / pb.totals(deciles, exposure, fitted)[0])
    head = {"kind": "knowledge", "row": "r", "target": "frequency", "option": "deciles"}
    lines = [
        {**head, "base": "as fitted", "task": "L1-O01", "log_ratios": (ratios + 0.01).tolist()},
        {**head, "base": "as fitted", "task": "L1-O02", "log_ratios": (ratios - 0.01).tolist()},
        {**head, "base": "as fitted", "task": "L1-O03", "log_ratios": [9.0] * 10},  # the task
        {**head, "base": "recalibrated", "task": "L1-O01", "log_ratios": [9.0] * 10},
        {**head, "base": "as fitted", "task": "L2-O01", "log_ratios": [9.0] * 10},
    ]
    factors = pb.open_factors(lines, "L1-O03")
    assert factors == {"r/frequency": pytest.approx(ratios.tolist())}
    corrected = pb.recalibrate(fitted, factors["r/frequency"])
    assert pb.totals(deciles, exposure, corrected)[0] == pytest.approx(
        pb.totals(deciles, exposure, lam)[0]
    )
    assert score(corrected, lam, exposure) > score(fitted, lam, exposure)
    with pytest.raises(ValueError, match="needs measure of the cell's other tasks"):
        pb.open_factors(lines, "L4-O01")


def test_blocks_of_a_column(pb):
    numeric = pb.codes_of(pd.Series([*range(100), math.nan]))
    assert np.bincount(numeric).tolist() == [1, *[10] * 10]  # the missing value is a block
    labels = pd.Series(pd.Categorical(["b", None, "b", "d"], categories=["a", "b", "c", "d"]))
    assert pb.codes_of(labels).tolist() == [1, 0, 1, 2]  # no block without a policy


def test_bits_of_a_total(pb):
    # Probe B of the design: 90 totals of the GLM to 2 %.
    assert 90 * pb.bits_per_number(0.0597158215, 0.02) == pytest.approx(284.68, abs=0.01)
    assert pb.bits_per_number(0.001, 0.02) == pb.bits_per_number(0.0, 0.02) == 0.0


def test_best_use_is_the_concave_envelope(pb):
    options = [(10.0, 0.004), (40.0, 0.005), (100.0, 0.02), (150.0, -1.0)]
    assert pb.best_use(options, 0.0) == 0.0
    assert pb.best_use(options, 5.0) == pytest.approx(0.002)
    assert pb.best_use(options, 10.0) == pytest.approx(0.004)
    assert pb.best_use(options, 55.0) == pytest.approx(0.012)  # between the first and the third
    assert pb.best_use(options, 1000.0) == pytest.approx(0.02)
    assert pb.best_use([], 7.0) == 0.0


# --- precision of a probe -------------------------------------------------------------------


def test_the_excess_is_affine_in_the_truth(pb, made):
    # Between two predictions the difference of the Excess has no other term in the truth.
    lam, exposure, prediction = made
    other = np.roll(lam, 1)

    def difference(truth: np.ndarray) -> float:
        return excess_deviance(prediction, truth, exposure) - excess_deviance(
            1.3 * prediction**0.9, truth, exposure
        )

    mixed = difference(0.3 * lam + 0.7 * other)
    assert mixed == pytest.approx(0.3 * difference(lam) + 0.7 * difference(other), rel=1e-9)


@pytest.mark.parametrize("a", [-18.0, -0.7, 0.4, 3.0])
def test_scaled_score_is_the_score_of_the_scaled_prediction(pb, made, a):
    lam, exposure, prediction = made
    world = pb.FrequencyWorld.of(lam, exposure)
    before = score(prediction, lam, exposure)
    block = np.arange(400)
    scaled = prediction.copy()
    scaled[block] *= math.exp(a)
    true, model = (float(np.sum((exposure * v)[block])) for v in (lam, prediction))
    found = pb.scaled_score(before, world.unit, true, model, a)
    assert found == pytest.approx(score(scaled, lam, exposure), abs=1e-10)
    # Affine in the total of the block, with the slope unit * a.
    more = pb.scaled_score(before, world.unit, true + 5.0, model, a)
    assert more - found == pytest.approx(5.0 * a * world.unit)


def test_the_floor_bounds_the_scale(pb):
    unit, true, model = 0.0024, 220.0, 200.0
    down, up = pb.largest_scale(0.9, unit, true, model, (-18.0, 9.0))
    assert down < 0.0 < up
    for a in (down, up):
        assert pb.scaled_score(0.9, unit, true, model, a) == pytest.approx(0.0, abs=1e-9)
    # A small block meets the format range before the floor when it is scaled down.
    down, up = pb.largest_scale(0.9, unit, 2.2, 2.0, (-18.0, 9.0))
    assert down == -18.0
    assert 0.0 < up < 9.0
    assert pb.largest_scale(-0.1, unit, true, model, (-18.0, 9.0)) == (0.0, 0.0)


def test_one_probe_reads_a_block_as_precisely_as_stated(pb, made):
    # End to end: scale a block, floor the other eleven worlds, read the published spread.
    lam, exposure, prediction = made
    world = pb.FrequencyWorld.of(lam, exposure)
    order = np.random.default_rng(7).permutation(lam.size)
    lines = pb.probe_precision(world, prediction, order)
    assert [line["share"] for line in lines] == list(pb.SHARES)
    assert lines[-1]["size"] == lam.size
    before = score(prediction, lam, exposure)
    for line in lines:
        block = order[: line["size"]]
        model = float(np.sum((exposure * prediction)[block]))
        true = float(np.sum((exposure * lam)[block]))
        for a, error in ((line["a_up"], line["error_up"]), (line["a_down"], line["error_down"])):
            a *= 0.98  # inside the floor
            probe = prediction.copy()
            probe[block] *= math.exp(a)
            scores = [score(probe, lam, exposure), *[-1.0] * 11]
            cell = cell_score(scores, [f"L0-H{w:02d}" for w in range(1, 13)], part="hidden")
            assert cell.n_floored == 11
            read = cell.sd * math.sqrt(12)
            assert abs(read - scores[0]) <= pb.world_half_width() * (1 + 1e-9)
            estimate = (read - before + world.unit * math.expm1(a) * model) / (world.unit * a)
            assert abs(estimate / true - 1.0) <= error / 0.98 * (1 + 1e-9)
    assert lines[0]["error_down"] < lines[0]["error_up"]


def test_one_policy_probes_match_brute_force(pb, made):
    lam, exposure, prediction = (values[:300] for values in made)
    world = pb.FrequencyWorld.of(lam, exposure)
    before = score(prediction, lam, exposure)
    changes = []
    for i in range(lam.size):
        probe = prediction.copy()
        probe[i] *= 2.0
        changes.append(abs(score(probe, lam, exposure) - before))
    found = pb.one_policy(world, prediction)
    assert found["doubled_median"] == pytest.approx(np.median(changes), rel=1e-6)
    assert found["doubled_max"] == pytest.approx(np.max(changes), rel=1e-6)
    assert found["lowest_max"] > found["doubled_max"]


# --- stronger actors ------------------------------------------------------------------------


def test_mixing_by_world_beats_one_candidate_for_the_whole_cell(pb):
    rng = np.random.default_rng(11)
    sigma, k = 0.05, 400  # 36 unknown Scores, 399 submissions, a spread of five steps of the grid
    gain = pb.mix_by_world(sigma, k, 3, rng, draws=60)
    assert gain == pytest.approx(sigma * pb.expected_max(3), rel=0.1)  # the best one everywhere
    whole = sigma / math.sqrt(12) * pb.expected_max(3)
    assert gain > 3.0 * whole
    # A spread far below the grid cannot be read with a few submissions.
    assert abs(pb.mix_by_world(1e-4, 12, 3, rng, draws=200)) < 2e-5


def test_scale_down_uses_up_the_floor(pb):
    share = np.array([1e-4, 0.01, 0.3, 1.0])
    a = -pb.scale_down(share, 0.2)
    assert np.all(a < 0.0)
    assert share * (np.exp(a) - 1.0 - a) == pytest.approx(0.2)


def test_the_prior_of_a_column_is_that_of_the_other_worlds(pb):
    worlds = [
        {"ratios": [0.1, -0.2], "shares": [0.25, 0.75], "square": 9.0},
        {"ratios": [0.3, -0.2], "shares": [0.25, 0.75], "square": 9.0},
    ]
    prior = pb.prior_of(worlds)
    assert prior.mean == pytest.approx((0.2, -0.2))
    assert prior.variance == pytest.approx(0.25 * 0.02 * 1.5)  # var(0.1, 0.3) = 0.02
    codes = [{"ratios": [], "shares": [], "square": v} for v in (0.01, 0.03)]
    assert pb.prior_of(codes) == ((), pytest.approx(0.02))
    other = {**worlds[1], "ratios": [0.3, -0.2, 0.0]}  # another number of blocks
    assert pb.prior_of([worlds[0], other]) == ((), 9.0)


def test_a_reader_who_knows_every_total_reaches_what_raking_reaches(pb, made):
    lam, exposure, _ = made
    rng = np.random.default_rng(12)
    blocks = [rng.integers(0, 5, lam.size), rng.integers(0, 8, lam.size)]
    effects = [0.05 * rng.standard_normal(n) for n in (5, 8)]
    prediction = lam * np.exp(sum(e[g] for e, g in zip(effects, blocks, strict=True)))
    ratios, shares = pb.log_ratios(blocks, exposure, prediction, lam)
    assert [float(np.sum(share)) for share in shares] == pytest.approx([1.0, 1.0])
    reader = pb.Reader(blocks, exposure, prediction, [0.0025, 0.0025])
    assert reader.averages.shape == (13, 13)
    assert reader.averages.sum(axis=1) == pytest.approx(2.0)  # one average of ones per column
    every = np.ones(13, dtype=bool)
    before = score(prediction, lam, exposure)
    known = reader.corrected(every, np.full(13, 1e-10), [np.concatenate(ratios)])[0]
    raked = pb.rake(prediction, exposure, blocks, pb.totals(blocks, exposure, lam))
    exact = score(raked, lam, exposure) - before
    assert score(known, lam, exposure) - before == pytest.approx(exact, rel=0.02)
    # Numbers that are only noise change next to nothing.
    ignored = reader.corrected(every, np.full(13, 1e6), [np.concatenate(ratios)])[0]
    assert ignored == pytest.approx(prediction, rel=1e-6)


def _reading_input(pb, seed):
    """Return features, a truth table and a prediction whose error lies in two columns."""
    rng = np.random.default_rng(seed)
    n = 4000
    features = pd.DataFrame({name: pd.Categorical(rng.integers(0, 10, n)) for name in pb.ONE_WAY})
    lam = 0.1 * np.exp(0.6 * rng.standard_normal(n))
    exposure = rng.integers(1, 366, n) / 365
    error = sum(0.1 * rng.standard_normal(10)[features[c].astype(int)] for c in ("fuel", "area"))
    table = pb.TruthTable(np.arange(1, n + 1), exposure, lam, 1000 * lam, 1000 * lam)
    return features, table, lam * np.exp(error + 0.3 * rng.standard_normal(n))


def test_reading_costs_what_it_says_and_gains_more_for_more_bits(pb):
    features, table, prediction = _reading_input(pb, 13)
    priors = {name: pb.Prior((), 0.02 if name in ("fuel", "area") else 1e-9) for name in pb.SMALL}
    head = {"task": "L0-O01", "row": "baseline-glm", "target": "frequency"}
    lines = pb.reading(head, features, prediction, table, priors)
    assert {line["option"] for line in lines} == {"one_way_deciles"}  # no code columns here
    best = [line for line in lines if line["how"] == "best"]
    assert [line["cost"] for line in best] == sorted(line["cost"] for line in best)
    assert best[0]["cost"] < 20.0 < best[-1]["cost"]
    model = np.bincount(features["fuel"].astype(int), weights=table.exposure * prediction)
    area = np.bincount(features["area"].astype(int), weights=table.exposure * prediction)
    share = np.concatenate([model / model.sum(), area / area.sum()])
    worth = share * 0.02 / pb.THETAS[-1]
    assert best[-1]["cost"] == pytest.approx(0.5 * np.sum(np.log2(worth)))
    assert best[-1]["gain"] > best[2]["gain"]
    simple = {line["level"]: line for line in lines if line["how"] == "simple"}
    assert tuple(simple) == pb.READS
    alike = pd.Categorical(["a"] * len(features))
    few = features.assign(region=alike, density=alike, vehicle_age=alike)
    # 110 - 27 = 83 blocks: nobody can read 91 of them.
    lines = pb.reading(head, few, prediction, table, priors)
    assert max(line["level"] for line in lines if line["how"] == "simple") == 64
    assert simple[16]["gain"] > simple[1]["gain"]
    assert simple[1]["bits"] > 1.0
    # A world at the floor cannot be probed.
    flat = np.full(table.exposure.size, 5.0)
    lines = pb.reading(head, features, flat, table, priors)
    assert all(line["gain"] == 0.0 for line in lines if line["how"] == "simple")
    # The pure premium has no simple prober: its Score is not affine in the total of a block.
    amount = pb.reading(
        {**head, "target": "pure_premium"}, features, 1000 * prediction, table, priors
    )
    assert {line["how"] for line in amount} == {"best"}


def test_the_columns_of_the_other_worlds_correct_a_common_error(pb):
    head = {"row": "r", "target": "frequency"}
    curve = np.linspace(-0.3, 0.3, 10)  # wrong in the same way in every world
    lines, inputs = [], {}
    for world in range(1, 5):
        features, table, _ = _reading_input(pb, 20 + world)
        prediction = table.lambda_true * np.exp(curve[features["fuel"].astype(int)])
        inputs[world] = features, table, prediction
        task = {"task": f"L0-O{world:02d}", **head}
        lines += pb.columns(task, features, prediction, table.exposure, table.lambda_true)
    priors = pb.column_priors(lines, "L0-O01")["r/frequency"]
    assert set(priors) == set(pb.SMALL)
    assert priors["fuel"].mean == pytest.approx(tuple(-curve), abs=0.1)
    features, table, prediction = inputs[1]
    found = pb.corrected(features, prediction, table.exposure, priors, worlds=3)
    before = score(prediction, table.lambda_true, table.exposure)
    assert score(found, table.lambda_true, table.exposure) > 1.0 - 0.1 * (1.0 - before)
    with pytest.raises(ValueError, match="needs columns of the cell's other tasks"):
        pb.column_priors(lines, "L1-O01")


def test_the_summary_of_the_stronger_actors(pb):
    head = {"kind": "reading", "row": "baseline-lightgbm", "target": "frequency", "score": 0.9}
    head |= {"option": "one_way_deciles"}
    lines = []
    for world, gain in ((1, 0.02), (2, 0.04)):
        task = {**head, "task": f"L2-O{world:02d}"}
        lines.append({**task, "how": "best", "level": 1e-6, "cost": 337.65, "gain_floored": gain})
        lines.append(
            {**task, "how": "simple", "level": 1, "cost": 1, "gain_floored": gain, "bits": 3.0}
        )
    text = "\n".join(pb.stronger_section(pb.Data(lines)))
    # 1,095 submissions return 1095 * log2(13) / 12 = 337.7 bits per world through the floor.
    assert "| bits of the floor | 1095 |" not in text
    assert "best reading, bits of the floor | 1095 | 0.0300 (0.0300 to 0.0300)" in text
    assert "simple prober | 3 | 0.0050" in text  # two reads for twelve worlds: a sixth of 0.03
    assert "| 1 | 3.00 (3.00 to 3.00) |" in text
    assert "Mixing by world" not in text  # no candidates here


# --- the commands ---------------------------------------------------------------------------


def test_run_and_summary_on_the_tiny_suite(pb, tmp_path, monkeypatch, capsys):
    for name in ("statsmodels", "lightgbm"):  # the run records their versions
        pytest.importorskip(name)
    monkeypatch.setattr(pb, "SUITE", "suite-tiny")
    label = "L4-O01"
    spec = get_suite("suite-tiny").task(label)
    task = open_task(label, suite="suite-tiny")
    _, test = task.split(spec.split_kind, float(spec.test_size))
    truth = scoring_table(task, test, None)
    rng = np.random.default_rng(8)
    lines = []
    for target, rows in pb.KNOWLEDGE_ROWS.items():
        exact = truth.lambda_true if target == "frequency" else truth.pp_true
        for row in rows:
            values = pb.published(exact * np.exp(0.1 * rng.standard_normal(exact.size)), target)
            folder = tmp_path / "base" / "submissions" / row
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / f"{label}.{target}.npy", values.astype("<f4"))
            found = task_score(values, truth, target)
            lines.append(
                {"kind": "score", "row": row, "task": label, "target": target, "score": found}
            )
    scores = tmp_path / "base" / "open_scores.jsonl"
    scores.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    out = str(tmp_path / "probing.jsonl")
    command = ["run", out, "--base", str(tmp_path / "base"), "--parts", "measure"]
    assert pb.main([*command, "--tasks", label]) == 0
    size = Path(out).stat().st_size
    assert pb.main([*command, "--tasks", label]) == 0  # nothing is left to do
    assert Path(out).stat().st_size == size
    capsys.readouterr()
    assert pb.main(["summary", out]) == 0
    text = capsys.readouterr().out
    assert "| one_way_all | " in text
    assert "| L4 | 50% | 1 of 1 |" in text

    alone = ["run", out, "--base", str(tmp_path / "base"), "--parts", "recalibrated"]
    assert pb.main([*alone, "--tasks", label]) == 2  # the tiny cell has no other open world
    assert "needs measure of the cell's other tasks" in capsys.readouterr().err
    hidden = next(s.task for s in get_suite("suite-tiny").tasks if s.visibility == "hidden")
    assert pb.main([*command, "--tasks", hidden]) == 2
    assert "is hidden: only open tasks" in capsys.readouterr().err
    scores.write_text(scores.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert pb.main([*command, "--tasks", label]) == 2
    assert "made from other predictions" in capsys.readouterr().err


def test_a_score_that_does_not_come_out_again_is_refused(pb, tmp_path):
    label = "L0-O01"
    task = open_task(label, suite="suite-tiny")
    _, test = task.split("random", 0.2)
    truth = scoring_table(task, test, None)
    folder = tmp_path / "submissions" / "baseline-glm"
    folder.mkdir(parents=True)
    np.save(folder / f"{label}.frequency.npy", truth.lambda_true.astype("<f4"))
    line = {"kind": "score", "row": "baseline-glm", "task": label, "target": "frequency"}
    text = json.dumps({**line, "score": 0.5}) + "\n"
    (tmp_path / "open_scores.jsonl").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"the file has 0\.5"):
        pb.measure(label, str(tmp_path), test, truth)


def test_every_variant_is_a_model_with_a_candidate_row(pb):
    names = [(variant.family, variant.name) for variant in pb.VARIANTS]
    assert len(set(names)) == len(names)
    for variant in pb.VARIANTS:
        assert pb.FAMILIES[variant.family][0] == variant.target
        assert hasattr(pb.models, variant.model)
    parts = [family for families in pb.FAMILIES_OF_PART.values() for family in families]
    assert sorted(parts) == sorted(pb.FAMILIES)
