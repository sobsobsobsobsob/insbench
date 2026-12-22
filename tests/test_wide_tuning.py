"""Tests of ``benchmarks/wide_tuning.py`` and of ``--override`` on the five tools (spec §14.3.8).

Only tuning worlds are built, at small sizes; every refusal is checked before anything is
generated or written.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from insbench.components import Reference
from insbench.components import inter as inter_module
from insbench.components import nonlin as nonlin_module
from insbench.config import KNOB_NAMES, LEVELS, resolve_knobs
from insbench.world import reference_sample

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
RESERVED_MESSAGE = (
    "{}: reserved worlds of v1.0 (4000-4019, 5000-5019, 10000-10999; D-157), used only by their "
    "registered acceptance tests; tune on dgp_seed 0-99"
)
TOOLS = ("score_table", "drift_table", "level4_tuning", "learning_curves", "realism")


def _load(name: str) -> ModuleType:
    """Load ``benchmarks/<name>.py`` by its path, leaving ``os.environ`` as it was."""
    environment = dict(os.environ)
    if str(BENCHMARKS) not in sys.path:
        sys.path.insert(0, str(BENCHMARKS))
    try:
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, BENCHMARKS / f"{name}.py")
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # so that its dataclasses and pickling find it
        spec.loader.exec_module(module)
        return module
    finally:
        os.environ.clear()
        os.environ.update(environment)


@pytest.fixture(scope="module")
def wt() -> ModuleType:
    return _load("wide_tuning")


# --- worlds ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["measure", "--first", "4000", "--last", "4000"], RESERVED_MESSAGE.format(4000)),
        (["margin", "--first", "10000", "--last", "10000"], RESERVED_MESSAGE.format(10000)),
        (["stepb", "--first", "5000", "--last", "5000"], RESERVED_MESSAGE.format(5000)),
        (
            ["measure", "--first", "99", "--last", "100"],
            "100: wide_tuning.py measure runs on dgp_seed 0-99 only",
        ),
        (
            ["stepb", "--first", "1015", "--last", "1015"],
            "1015: wide_tuning.py stepb runs on dgp_seed 0-99 only",
        ),
        (
            ["margin", "--first", "199", "--last", "200"],
            "200: wide_tuning.py margin runs on dgp_seed 0-199 only",
        ),
        (
            ["stepb", "--first", "0", "--last", "0", "--dictionary-worlds", "0-50"],
            "0: task worlds among the dictionary worlds",
        ),
    ],
)
def test_commands_refuse_worlds_outside_their_range(wt, tmp_path, capsys, argv, message):
    path = tmp_path / "out.jsonl"
    assert wt.main([argv[0], str(path), *argv[1:]]) == 2
    assert capsys.readouterr().err.startswith(f"error: {message}")
    assert not path.exists()


def test_margin_accepts_worlds_up_to_199(wt):
    assert wt.check_worlds("margin", range(150, 200)) == tuple(range(150, 200))
    with pytest.raises(ValueError, match="runs on dgp_seed 0-99 only"):
        wt.check_worlds("measure", [150])


def test_measure_refuses_a_third_pass(wt, tmp_path):
    with pytest.raises(ValueError, match="at most 2 passes"):
        wt.run_measure(str(tmp_path / "m.jsonl"), [0], ["narrow"], [0], 1, pass_number=3)


def test_procedure_constants():
    wt = _load("wide_tuning")
    assert (wt.STEP_B_MARGIN, wt.R3_FLOOR, wt.SHARE, wt.MAX_PASSES) == (0.010, 1.25, 0.95, 2)


def test_drift_world_is_that_of_setting_f():
    wt = _load("wide_tuning")
    drift_table = _load("drift_table")
    assert dict(wt.DRIFT_OVERRIDES) == drift_table.SETTINGS["F"]


# --- measure, margin, step B ----------------------------------------------------------------------


@pytest.mark.parametrize("structure", ["narrow", "wide"])
def test_measure_world_fields(wt, structure):
    row = wt.measure_world((2, structure, 3, 5_000, 1))
    assert row["world_error"] is None
    assert set(row["condition"]) == {"frequency", "severity", "drift"}
    for value in (*row["condition"].values(), row["condition_all"]):
        assert 1.0 <= value < wt.MAX_CONDITION
    assert set(row["relativity"]) == set(wt.TRUTH_FEATURES)
    assert len(row["relativity"]) == 9
    assert all(value >= 1.0 for value in row["relativity"].values())
    assert set(row["core_range"]) == {"driver_age", "bonus_malus"}
    assert -1.0 <= row["corr_log_lambda_log_mu"] <= 1.0
    assert row["lambda_max"] > 0
    assert row["drift_seconds"] is not None  # the preset of level 2 has no drift world
    if structure == "wide":
        assert isinstance(row["candidate"], int)
        assert row["nonlinear_share"] >= nonlin_module.NU_MIN
    else:
        assert row["candidate"] is None
    json.dumps(row)


def test_measure_reads_the_drift_world_of_the_level_4_preset(wt):
    row = wt.measure_world((4, "narrow", 3, 5_000, 1))
    assert row["drift_seconds"] is None
    assert row["condition"]["drift"] >= 1.0


def test_condition_all_covers_the_drift_world_built_a_second_time(wt, monkeypatch):
    # At levels 0-3 the drift world of setting F comes from a second build (spec §14.2.12:
    # the largest condition number over all fits is what D-177 records).
    real = wt.build_world

    def build(knobs: Any, dgp_seed: int, **kwargs: Any) -> Any:
        world = real(knobs, dgp_seed, **kwargs)
        if knobs.concept_drift > 0:
            work = np.asfortranarray(np.arange(8.0).reshape(4, 2) ** 2)
            nonlin_module.solve_centred(work, ["a"], what="a fit")
        return world

    def solve(work: Any, labels: Any, *, what: str) -> Any:
        coef, intercept, condition = solver(work, labels, what=what)
        return coef, intercept, 5_000.0 if what == "a fit" else condition

    solver = wt._numerics.solve_centred
    monkeypatch.setattr(wt._numerics, "solve_centred", solve)
    monkeypatch.setattr(wt, "build_world", build)
    assert wt.measure_world((1, "wide", 3, 5_000, 1))["condition_all"] == 5_000.0


def test_condition_spy_restores_the_solver(wt):
    from insbench.components import _features

    before = _features.solve_centred
    with wt.condition_spy() as recorded:
        assert _features.solve_centred is not before
    assert _features.solve_centred is before
    assert inter_module.solve_centred is before
    assert recorded == []


def test_data_values_are_inside_q01_and_q99(wt):
    reference = Reference(*reference_sample(5, n_ref=5_000))
    for name in ("driver_age", "density"):
        values = wt.data_values(reference, name)
        raw = np.sort(np.asarray(reference.view.raw(name), dtype=np.float64))
        n = len(raw)
        q01, q99 = raw[math.ceil(n / 100) - 1], raw[math.ceil(99 * n / 100) - 1]
        assert values.min() == q01
        assert values.max() == q99
        assert np.array_equal(values, np.unique(raw[(raw >= q01) & (raw <= q99)]))


def test_margin_world_records_every_candidate(wt):
    row = wt.margin_world((1, 4, 5_000))
    assert row["shares"]
    if row["candidate"] is not None:
        assert len(row["shares"]) == row["candidate"] + 1
        assert row["shares"][-1] >= nonlin_module.NU_MIN
    assert row["margin"] == min(abs(s - nonlin_module.NU_MIN) for s in row["shares"])
    assert nonlin_module._nonlinear_share.__name__ == "_nonlinear_share"


def test_stepb_variant_needs_its_own_flag(wt):
    assert inter_module._WIDE_FORMS is False
    with pytest.raises(RuntimeError, match="runs with _WIDE_FORMS = True"):
        wt.stepb_task((0, "A+B", 20_000, tuple(range(20, 22))))


# --- summary --------------------------------------------------------------------------------------


def _measure_row(level: int, structure: str, w: int, scale: float) -> dict[str, Any]:
    features = _load("wide_tuning").TRUTH_FEATURES
    return {
        "level": level,
        "structure": structure,
        "dgp_seed": w,
        "pass": 1,
        "seconds": 0.5,
        "world_error": None,
        "condition": {"frequency": 10.0, "severity": 11.0, "drift": 12.0},
        "condition_all": 13.0,
        "candidate": 0 if structure == "wide" else None,
        "nonlinear_share": 0.4 if structure == "wide" else None,
        "corr_log_lambda_log_mu": 0.5,
        "lambda_max": scale,
        "relativity": dict.fromkeys(features, scale),
        "core_range": {"driver_age": 1.5, "bonus_malus": 1.1 if w == 0 else 2.0},
    }


def test_realism_verdicts(wt):
    rows = [_measure_row(2, "narrow", w, 2.0) for w in range(20)]
    rows += [_measure_row(2, "wide", w, 1.5 if w else 3.0) for w in range(20)]
    verdict = wt.realism_verdicts(rows, 2)
    assert verdict["r1"]["driver_age"] == pytest.approx(0.95)
    assert verdict["r1_failing"] == []
    assert verdict["r2"] == pytest.approx(0.95)
    assert verdict["r3"] == {"driver_age": 1.0, "bonus_malus": pytest.approx(0.95)}
    assert verdict["holds"]
    rows[-1]["lambda_max"] = 9.0
    assert not wt.realism_verdicts(rows, 2)["holds"]
    assert wt.realism_verdicts(rows, 3) is None


def test_realism_verdicts_are_complete_only_at_the_protocol_size(wt):
    rows = [_measure_row(2, s, w, 2.0) for s in ("narrow", "wide") for w in range(100)]
    assert wt.realism_verdicts(rows, 2)["complete"]
    assert not wt.realism_verdicts(rows[1:], 2)["complete"]
    small = [{**r, "n_ref": 2_000} if r["dgp_seed"] == 5 else r for r in rows]
    assert not wt.realism_verdicts(small, 2)["complete"]
    protocol = [{**r, "n_ref": wt.N_REF} for r in rows]
    assert wt.realism_verdicts(protocol, 2)["complete"]


def test_step_b_rule(wt):
    rows = []
    for w in range(10):
        rows.append({"dgp_seed": w, "variant": "A", "score_dict": 0.90, "score_lightgbm": 0.88})
        rows.append({"dgp_seed": w, "variant": "A+B", "score_dict": 0.87, "score_lightgbm": 0.88})
    rule = wt.step_b_rule(rows)
    assert rule["difference"] == pytest.approx(0.03)
    assert rule["adopted"]
    for row in rows:
        if row["variant"] == "A+B":
            row["score_dict"] = 0.895
    assert not wt.step_b_rule(rows)["adopted"]
    assert wt.step_b_rule(rows[:1]) is None


def test_summary_prints_the_tables(wt, tmp_path):
    measure = tmp_path / "measure.jsonl"
    margin = tmp_path / "margin.jsonl"
    stepb = tmp_path / "stepb.jsonl"
    rows = [_measure_row(2, s, w, 2.0) for s in ("narrow", "wide") for w in range(3)]
    measure.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    margin.write_text(json.dumps({"level": 1, "dgp_seed": 0, "shares": [0.3], "margin": 0.05}))
    stepb.write_text("")
    text = wt.summary(str(measure), str(margin), str(stepb))
    assert "| 2 | narrow | 10.0 / 11.0 / 12.0; 13.0 | 0 (of 3) | n/a | n/a |" in text
    assert "| 2 | wide | 10.0 / 11.0 / 12.0; 13.0 | 0 (of 3) | 1.00 / 0 | — |" in text
    assert "Smallest candidate margin: 0.05 over 1 worlds (must exceed 1e-06: yes)." in text
    assert "| — | — | — | — | — |" in text


# --- --override on the five tools ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["score_table", "drift_table", "realism"])
def test_parse_override(name):
    parse = _load(name).parse_override
    assert parse("world_structure=wide") == ("world_structure", "wide")
    assert parse('world_structure="wide"') == ("world_structure", "wide")
    assert parse("signal_strength=0.5") == ("signal_strength", 0.5)
    assert parse("n_interactions=3") == ("n_interactions", 3)
    assert parse("missing_mechanism=MNAR") == ("missing_mechanism", "MNAR")
    for text in ("world_structure", "no_such_knob=1", "=wide"):
        with pytest.raises(argparse.ArgumentTypeError, match="KNOB_NAMES"):
            parse(text)
    assert all(parse(f"{knob}=1")[0] == knob for knob in KNOB_NAMES)


def _run_argv(name: str) -> list[str]:
    if name == "level4_tuning":
        return ["screen", "out.jsonl"]
    return ["run", "out.jsonl"]


@pytest.mark.parametrize("name", TOOLS)
def test_override_reaches_the_overrides(name):
    module = _load(name)
    plain = module.parse_args(_run_argv(name))
    assert plain.overrides is None
    args = module.parse_args(
        [*_run_argv(name), "--override", "world_structure=wide", "--override", "frailty_var=0.5"]
    )
    assert args.overrides == {"world_structure": "wide", "frailty_var": 0.5}


@pytest.mark.parametrize("name", TOOLS)
def test_override_refuses_two_values_of_one_knob(name):
    module = _load(name)
    argv = [*_run_argv(name), "--override", "frailty_var=0.5", "--override", "frailty_var=0.7"]
    with pytest.raises(SystemExit) as exit_info:
        module.parse_args(argv)
    assert exit_info.value.code == 2


def test_override_and_overrides_merge():
    score_table = _load("score_table")
    argv = ["run", "x.jsonl", "--overrides", '{"signal_strength": 0.45}']
    args = score_table.parse_args([*argv, "--override", "world_structure=wide"])
    assert args.overrides == {"signal_strength": 0.45, "world_structure": "wide"}
    with pytest.raises(SystemExit):
        score_table.parse_args([*argv, "--override", "signal_strength=0.5"])


def test_drift_table_override_of_a_drift_knob_needs_one_setting():
    drift_table = _load("drift_table")
    with pytest.raises(SystemExit):
        drift_table.parse_args(["run", "x.jsonl", "--override", "inflation=0.05"])
    args = drift_table.parse_args(
        ["run", "x.jsonl", "--setting", "S", "--override", "inflation=0.05"]
    )
    assert args.overrides == {"inflation": 0.05}


def test_level4_tuning_refuses_the_tuned_and_defect_knobs():
    level4_tuning = _load("level4_tuning")
    for knob in ("missing_rate", "error_rate", "duplicate_rate"):
        with pytest.raises(ValueError, match="--override cannot set"):
            level4_tuning.check_extra({knob: 0.1})
    level4_tuning.check_extra({"world_structure": "wide"})


def test_level4_tuning_lines_gain_overrides_only_with_override():
    level4_tuning = _load("level4_tuning")
    plain = level4_tuning.screen_identity(0, 0, 0, 1_000)
    assert "overrides" not in plain
    line = level4_tuning.screen_identity(0, 0, 0, 1_000, {"world_structure": "wide"})
    assert line["overrides"] == '{"world_structure": "wide"}'
    assert line["knobs"]["world_structure"] == "wide"
    twin = level4_tuning.confirm_identity(
        None, 0, 0, 1_000, level4_tuning.CLEAN, "random", "Null", {"world_structure": "wide"}
    )
    assert twin["knobs"]["world_structure"] == "wide"
    assert twin["knobs"]["missing_rate"] == 0.0


def test_drift_table_rows_carry_the_override():
    drift_table = _load("drift_table")
    row = drift_table.row_identity(0, 0, "F", seed=0, overrides={"world_structure": "wide"})
    assert json.loads(row["overrides"])["world_structure"] == "wide"
    assert row["knobs"]["world_structure"] == "wide"


@pytest.mark.parametrize(
    ("name", "argv"),
    [
        ("score_table", ["run", "{path}", "--first", "4000", "--last", "4000"]),
        ("score_table", ["run", "{path}", "--first", "0", "--last", "0", "--seed", "10500"]),
        ("drift_table", ["run", "{path}", "--first", "5000", "--last", "5000", "--seed", "0"]),
        ("drift_table", ["run", "{path}", "--first", "0", "--last", "0", "--seed", "4010"]),
        ("learning_curves", ["run", "{path}", "--first", "10000", "--last", "10000"]),
        ("learning_curves", ["run", "{path}", "--first", "0", "--last", "0", "--seed", "5000"]),
        ("level4_tuning", ["screen", "{path}", "--first", "4000", "--last", "4000"]),
    ],
)
def test_reserved_worlds_stay_refused_with_override(tmp_path, capsys, name, argv):
    path = tmp_path / "out.jsonl"
    command = [part.format(path=path) for part in argv] + ["--override", "world_structure=wide"]
    assert _load(name).main(command) == 2
    assert "error:" in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["--first", "4000", "--last", "4000"],
        ["--first", "0", "--last", "0", "--seed", "10000"],
    ],
)
def test_realism_refuses_reserved_worlds_with_override(tmp_path, argv):
    path = tmp_path / "out.jsonl"
    with pytest.raises(SystemExit) as exit_info:
        _load("realism").main(["run", str(path), *argv, "--override", "world_structure=wide"])
    assert exit_info.value.code == 2
    assert not path.exists()


@pytest.mark.parametrize("name", ["score_table", "learning_curves", "drift_table"])
@pytest.mark.parametrize("world", ["1015", "2000", "3019"])
@pytest.mark.parametrize("seed", [[], ["--seed", "0"]])
def test_acceptance_worlds_are_refused_with_override(tmp_path, capsys, name, world, seed):
    # The protocol modes of v0.1-v0.4 run without --override only (spec §14.14.1).
    path = tmp_path / "out.jsonl"
    argv = ["run", str(path), "--levels", "2", "--first", world, "--last", world, *seed]
    assert _load(name).main([*argv, "--override", "world_structure=wide"]) == 2
    assert "pre-registered" in capsys.readouterr().err
    assert not path.exists()


def test_realism_rows_gain_the_override(tmp_path):
    realism = _load("realism")
    path = tmp_path / "realism.jsonl"
    count = realism.run(
        str(path), [0], ["default"], [0], 2_000, 1, seed=0, overrides={"world_structure": "wide"}
    )
    assert count == 1
    row = json.loads(path.read_text().splitlines()[0])
    assert json.loads(row["overrides"]) == {"world_structure": "wide"}
    assert realism.run(str(path), [0], ["default"], [0], 2_000, 1, seed=0) == 1  # another task


def test_score_table_rows_gain_the_override(tmp_path):
    score_table = _load("score_table")
    path = tmp_path / "scores.jsonl"
    argv = ["run", str(path), "--levels", "0", "--first", "0", "--last", "0", "--seed", "0"]
    assert score_table.main([*argv, "--ceilings-only", "--override", "world_structure=wide"]) == 0
    row = json.loads(path.read_text().splitlines()[0])
    assert row["overrides"] == '{"world_structure": "wide"}'
    assert row["knobs"]["world_structure"] == "wide"


# --- step 1c: criteria, the forms of step B and the level verdicts --------------------------------


def test_criteria_world_measures_the_acceptance_quantities(wt):
    row = wt.criteria_world((0, "wide", "default", 0, 20_000))
    assert row["frequency_target"] == 0.10
    assert row["severity_target"] == LEVELS[0].knobs.target_sev
    assert row["frequency"] == pytest.approx(0.10, rel=0.1)
    assert 0.0 <= row["wald_p"] <= 1.0
    assert row["wald_df"] > 1
    assert row["constants"] == wt.family_risk.constants_key()
    tail = wt.criteria_world((1, "wide", "gamma_tail", 0, 20_000))
    assert tail["wald_p"] is None
    assert tail["severity"] != row["severity"]


def test_criteria_reads_the_period_truth_at_level_4(wt):
    from insbench import make_task

    row = wt.criteria_world((4, "wide", "default", 1, 5_000))
    task = make_task(4, n_policies=5_000, dgp_seed=1, seed=0, overrides={"world_structure": "wide"})
    clean = task.clean_data(task.data)
    rate = task.truth(clean)["lambda_true"].to_numpy()
    exposure = np.asarray(clean.exposure)
    assert row["frequency_target"] == pytest.approx(np.average(rate, weights=exposure), rel=1e-12)
    assert row["frequency"] == pytest.approx(clean.claim_count.sum() / exposure.sum(), rel=1e-12)


def test_severity_settings_are_those_of_the_criterion(wt):
    realism = _load("realism")
    for name, overrides in wt.SEVERITY_SETTINGS.items():
        assert dict(realism.SETTINGS[name]) == dict(overrides)
    assert wt.criteria_settings(2) == ("default", "lognormal_tail", "gamma_tail")
    assert wt.criteria_settings(3) == ("default",)


def test_judge_needs_every_world_unless_partial(wt):
    assert wt.judge(0, "c", {0: True, 1: True}, range(2)).holds is True
    assert wt.judge(0, "c", {0: True}, range(2)).holds is None
    assert wt.judge(0, "c", {0: True}, range(2), partial=True).holds is True
    assert wt.judge(0, "c", {}, range(2), partial=True).holds is None
    assert wt.judge(0, "c", {0: False}, range(2)).holds is False
    assert wt.judge(3, "c", {0: False, 1: True}, range(2), allowed=1).holds is True
    assert wt.judge(3, "c", {0: False, 1: False}, range(2), allowed=1).holds is False


def _level1_scores(additive: float = 0.999, linear: float = 0.8) -> list[dict[str, Any]]:
    return [
        {
            "level": 1,
            "dgp_seed": w,
            "seed": 0,
            "overrides": json.dumps({"world_structure": "wide"}),
            "models": [],
            "additive_ceiling": additive,
            "linear_ceiling": linear,
        }
        for w in range(100)
    ]


def test_score_checks_read_the_wide_lines_of_sample_seed_0(wt):
    rows = _level1_scores()
    assert [c.holds for c in wt.score_checks(1, rows, False)] == [True, True]
    assert [c.holds for c in wt.score_checks(1, rows[:99], False)] == [None, None]
    narrow = [{**r, "overrides": "{}", "additive_ceiling": 0.1} for r in rows]
    seeds = [{**r, "seed": 1, "additive_ceiling": 0.1} for r in rows]
    assert [c.holds for c in wt.score_checks(1, [*rows, *narrow, *seeds], False)] == [True, True]
    assert [c.holds for c in wt.score_checks(1, _level1_scores(0.97), False)] == [False, True]
    assert [c.holds for c in wt.score_checks(1, _level1_scores(linear=0.93), False)] == [
        True,
        False,
    ]


def test_criteria_checks_use_the_protocol_size(wt):
    rows = [
        {
            "level": 3,
            "structure": "wide",
            "setting": "default",
            "dgp_seed": w,
            "n_policies": 1_000_000,
            "frequency": 0.1015,
            "frequency_target": 0.1,
            "wald_p": None,
        }
        for w in range(20)
    ]
    assert [c.holds for c in wt.criteria_checks(3, rows, False)] == [True]
    rows[4]["frequency"] = 0.1021
    assert [c.holds for c in wt.criteria_checks(3, rows, False)] == [False]
    small = [{**r, "n_policies": 1000} for r in rows]
    assert [c.holds for c in wt.criteria_checks(3, small, False)] == [None]


def test_forms_refuses_a_plain_file_name_and_unknown_tools(wt, tmp_path, capsys):
    wide = ["--override", "world_structure=wide"]
    plain, named = str(tmp_path / "scores.jsonl"), str(tmp_path / "forms_scores.jsonl")
    for argv, message in (
        (["score_table", "run", plain, *wide], "must be called forms_..."),
        (["score_table", "run", named], "needs --override world_structure=wide"),
        (["score_table", "summary", named, *wide], "takes run, then a file name"),
        (["generation", "run", named, *wide], "forms runs score_table"),
        (["family_risk", "confirm", named], "takes fr1 or fr2"),
    ):
        assert wt.main(["forms", *argv]) == 2
        assert message in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("workers", ["1", "2"])
def test_forms_switches_the_flag_in_every_process(wt, tmp_path, workers):
    # In a process of its own: the workers of ``forms`` run wide_tuning.py as their main module.
    path = tmp_path / "forms_measure.jsonl"
    command = [sys.executable, str(BENCHMARKS / "wide_tuning.py"), "forms", "wide_tuning"]
    command += ["measure", str(path), "--levels", "2", "--structures", "wide", "--last", "1"]
    command += ["--n-ref", "2000", "--workers", workers]
    subprocess.run(command, check=True, capture_output=True)
    rows = wt.read_lines(str(path))
    assert [r["forms"] for r in rows] == [True, True]
    assert wt.main(["measure", str(path), "--levels", "2", "--n-ref", "2000"]) == 2  # step A


def test_forms_restores_the_flag_and_the_environment(wt, tmp_path):
    path = tmp_path / "forms_criteria.jsonl"
    argv = ["criteria", str(path), "--levels", "3", "--last", "0", "--n-policies", "2000"]
    assert wt.run_forms("wide_tuning", argv) == 0
    assert inter_module._WIDE_FORMS is False
    assert wt.FORMS_VARIABLE not in os.environ
    assert wt.read_lines(str(path))[0]["forms"] is True


def _summary_files(tmp_path: Path) -> list[str]:
    measure = [
        _measure_row(level, structure, w, 1.0)
        for level in range(5)
        for structure in ("narrow", "wide")
        for w in range(3)
    ]
    paths = []
    for name, rows in (("measure", measure), ("margin", []), ("stepb", [])):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        paths.append(str(path))
    return paths


def test_summary_leaves_incomplete_levels_open_and_applies_the_no_go_rule(wt, tmp_path):
    paths = _summary_files(tmp_path)
    text = wt.summary(*paths)
    assert "- candidate levels: none; open: 0, 1, 2, 3, 4" in text
    assert "- no-go rule (spec §14.2.11, step 4): open" in text
    scores = tmp_path / "ceilings.jsonl"
    rows = [
        {**r, "level": 2, "additive_ceiling": 0.95, "linear_ceiling": 0.7} for r in _level1_scores()
    ]
    scores.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    text = wt.summary(*paths, scores=[str(scores)])
    assert "- candidate levels: none; open: 0, 1, 3, 4" in text
    assert "FAIL: 1 - additive >= 0.08" in text
    assert "FIRES if this is the last pass" in text
    assert "**rehearsal**" not in text
    assert "**rehearsal**" in wt.summary(*paths, partial=True)


def test_summary_refuses_missing_and_misplaced_files(wt, tmp_path):
    paths = _summary_files(tmp_path)
    with pytest.raises(ValueError, match="no such file"):
        wt.summary(*paths, scores=[str(tmp_path / "absent.jsonl")])
    formed = tmp_path / "forms_scores.jsonl"
    formed.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="go to the --forms-"):
        wt.summary(*paths, scores=[str(formed)])
    with pytest.raises(ValueError, match=r"only forms_\.\.\. files go to the --forms-"):
        wt.summary(*paths, forms_scores=[paths[0]])


def test_summary_of_step_a_b_alone(wt, tmp_path):
    paths = _summary_files(tmp_path)
    formed = tmp_path / "forms_measure.jsonl"
    formed.write_bytes(Path(paths[0]).read_bytes())
    wide, narrow = tmp_path / "wide.jsonl", tmp_path / "narrow.jsonl"
    rows = _level1_scores()
    wide.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    narrow.write_text(json.dumps({**rows[0], "overrides": "{}"}) + "\n", encoding="utf-8")
    text = wt.summary(str(formed), *paths[1:], scores=[str(narrow)])
    assert "**step A + B**: every table above but the last is from forms_... files." in text
    with pytest.raises(ValueError, match="step A and step A \\+ B are mixed"):
        wt.summary(str(formed), *paths[1:], scores=[str(wide)])
    with pytest.raises(ValueError, match="leave out --forms-"):
        wt.summary(str(formed), *paths[1:], forms_scores=[str(formed)])


def test_tools_after_the_flag_of_step_b_is_removed(wt, tmp_path, monkeypatch, capsys):
    # The registration entry deletes _WIDE_FORMS, and the constants of the forms if step B is
    # rejected (spec §14.2.6); confirm, mark and the reference rows run after it.
    monkeypatch.delattr(inter_module, "_WIDE_FORMS")
    assert wt.family_risk.stamp()["forms"] is True
    monkeypatch.delattr(inter_module, "FORM_PROBABILITIES")
    assert wt.family_risk.stamp()["forms"] is False
    path = str(tmp_path / "forms_x.jsonl")
    assert wt.main(["stepb", path]) == 2
    assert "step B is decided" in capsys.readouterr().err
    assert wt.main(["forms", "wide_tuning", "measure", path]) == 2
    assert not hasattr(inter_module, "_WIDE_FORMS")


def test_step_b_needs_both_conditions(wt):
    rows = [
        {
            "dgp_seed": w,
            "variant": variant,
            "score_dict": score,
            "score_lightgbm": 0.5,
            "n_policies": 200_000,
            "dictionary_worlds": "20-99",
        }
        for w in range(10)
        for variant, score in (("A", 0.9), ("A+B", 0.85))
    ]

    def checks(value: bool | None) -> dict[int, list[Any]]:
        return {level: [wt.Check(level, "c", value, "")] for level in range(5)}

    def verdict(*arguments: Any) -> str:
        line = next(x for x in wt._step_b_lines(rows, *arguments, False) if x.startswith("| 0-9"))
        return str(line.rstrip(" |").rsplit("| ", 1)[1])

    assert verdict(checks(True), None).startswith("open: condition 1 holds")
    assert verdict(checks(True), checks(True)) == "yes"
    assert verdict(checks(True), checks(False)) == "no"
    assert verdict(checks(True), checks(None)) == "open"
    assert verdict(checks(False), checks(False)) == "yes"  # nothing that A alone meets breaks
    rows[1]["n_policies"] = 1000
    assert verdict(checks(True), checks(True)).startswith("open (not the protocol")


def _drift_rows(level: int, margin: float = 0.5, noise: float = 0.05) -> list[dict[str, Any]]:
    """Lines of a complete drift screen, confirmation and noise run (setting S and F, P)."""
    drift = _load("drift_table")
    rows = []
    for setting in drift.SETTINGS:
        knobs = drift.setting_overrides(setting, {"world_structure": "wide"})
        head = {
            "level": level,
            "setting": setting,
            "overrides": drift.overrides_key(knobs),
            "level_trend": None,
            "level_trend_override": None,
            "failures": [],
            "oracle_ok": True,
        }

        def line(
            w: int, seed: int, value: float, mode: str, head: dict[str, Any] = head
        ) -> dict[str, Any]:
            names = ("Null", "PoissonGLM") if mode == "full" else ("Null",)
            sampling = "seed = 0" if seed == 0 else drift.SEED_RANGE
            return {
                **head,
                "dgp_seed": w,
                "seed": seed,
                "mode": mode,
                "sampling": sampling,
                "results": {name: {"margin": value} for name in names},
                "frozen_oracle": {"margin": value},
            }

        rows += [line(w, 0, margin, "proxies") for w in range(100)]
        rows += [line(w, 0, margin, "full") for w in range(20)]
        rows += [line(0, s, margin + noise * (-1) ** s, "full") for s in range(1, 21)]
    return rows


def test_drift_checks_apply_the_tuning_rule(wt):
    rows = _drift_rows(1)
    checks = wt.drift_checks(1, rows, False)
    assert len(checks) == 10  # three per setting and the Oracle
    assert all(c.holds for c in checks), checks
    # Margins of 0.15 are positive but only 2.9 sd (sd 0.0513) from zero: only step 3 fails.
    weak = wt.drift_checks(1, _drift_rows(1, margin=0.15), False)
    assert [c.name for c in weak if c.holds is False] == [
        f"drift {setting}: margin >= 4 sd for every model (tuning rule, step 3)"
        for setting in ("F", "S", "P")
    ]
    small = wt.drift_checks(1, _drift_rows(1, margin=0.015, noise=0.001), False)
    assert [c.name for c in small if c.holds is False] == [
        f"drift {setting}: both proxies >= 0.02 (tuning rule, step 2)"
        for setting in ("F", "S", "P")
    ]
    # A noise fit without a Score leaves the sd of its model, and so the rule, undecided.
    broken = [
        {**r, "results": {**r["results"], "PoissonGLM": {"margin": math.nan}}}
        if r["seed"] == 7
        else r
        for r in rows
    ]
    assert sum(c.holds is None for c in wt.drift_checks(1, broken, False)) == 3
    # Without one noise run the rule of 4 sd has no verdict; narrow lines do not count.
    missing = [r for r in rows if r["seed"] != 20]
    assert sum(c.holds is None for c in wt.drift_checks(1, missing, False)) == 3
    narrow = [{**r, "overrides": r["overrides"].replace("wide", "narrow")} for r in rows]
    assert all(c.holds is None for c in wt.drift_checks(1, narrow, False))
    assert all(c.holds is None for c in wt.drift_checks(2, rows, False))


PRESET_CANDIDATE = 7
"""The candidate of ``level4_tuning.py`` with the rates of the level-4 preset (D-140)."""


def test_the_level_4_chain_is_judged_on_the_preset(wt):
    tool = _load("level4_tuning")
    assert wt.preset_candidate() == PRESET_CANDIDATE
    knobs = resolve_knobs(4).to_dict()
    assert resolve_knobs(4, tool.candidate_overrides(PRESET_CANDIDATE)).to_dict() == knobs
    assert resolve_knobs(4, tool.candidate_overrides(0)).to_dict() != knobs


def test_level4_checks_ignore_other_candidates_and_say_so(wt):
    lines = [
        {**line, "candidate": 0} if line["candidate"] == PRESET_CANDIDATE else line
        for line in _level4_confirm_lines(0.1)
    ]
    checks = wt.level4_checks(lines, False)
    assert [c.holds for c in checks] == [None, None]
    assert all("lines of candidate 0 ignored (the preset is 7)" in c.text for c in checks)


def _level4_confirm_lines(drop: float) -> list[dict[str, Any]]:
    tool = _load("level4_tuning")
    extra = {"world_structure": "wide"}
    lines = []

    def add(w: int, seed: int, version: str, split: str, model: str, score: float) -> None:
        candidate = PRESET_CANDIDATE if version == tool.OBSERVED else None
        line = tool.confirm_identity(
            candidate, w, seed, tool.N_POLICIES, version, split, model, extra
        )
        line |= {"score": score, "prediction_ok": True, "seconds": 0.0, "make_task_s": 0.0}
        line |= {"job_id": f"{w}-{seed}-{version}-{split}", "warnings": [], "n_warnings": 0}
        lines.append(line)

    runs = [(w, 0) for w in range(20)] + [(0, seed) for seed in tool.NOISE_SEEDS]
    for w, seed in runs:
        noise = 0.01 * (-1) ** seed if seed else 0.0
        for model in tool.L42_MODELS:
            add(w, seed, tool.CLEAN, tool.RANDOM, model, 0.6)
            add(w, seed, tool.OBSERVED, tool.RANDOM, model, 0.6 - drop + noise)
        if seed == 0:
            for model in tool.L41_MODELS:
                add(w, seed, tool.OBSERVED, tool.OUT_OF_TIME, model, 0.5)
                if model not in tool.L42_MODELS:
                    add(w, seed, tool.OBSERVED, tool.RANDOM, model, 0.5)
    return lines


def test_level4_checks_take_the_verdict_of_the_tuning_rule(wt):
    lines = _level4_confirm_lines(0.1)
    checks = wt.level4_checks(lines, False)
    assert [c.holds for c in checks] == [None, True]  # no screen lines
    assert "of 20, smallest ratio" in checks[1].text
    assert [c.holds for c in wt.level4_checks(_level4_confirm_lines(0.02), False)] == [None, False]
    assert wt.level4_checks(lines[:-1], False)[1].holds is None
    failed = [dict(line) for line in lines]
    world = next(x for x in failed if x["dgp_seed"] == 3 and x["split"] == "out_of_time")
    world["prediction_ok"] = False  # L4.1 fails although every drop passes
    assert wt.level4_checks(failed, False)[1].holds is False
    narrow = [{k: v for k, v in line.items() if k != "overrides"} for line in lines]
    assert [c.holds for c in wt.level4_checks(narrow, False)] == [None, None]


def test_level4_checks_read_the_screen(wt):
    tool = _load("level4_tuning")
    one = tool.screen_line((PRESET_CANDIDATE, 0, 0, 5_000, {"world_structure": "wide"}))
    one |= {"n_policies": tool.N_POLICIES, "passes": True}
    lines = [{**one, "dgp_seed": w} for w in range(100)]
    assert wt.level4_checks(lines, False)[0].holds is True
    assert wt.level4_checks(lines[:-1], False)[0].holds is None
    lines[7]["passes"] = False
    check = wt.level4_checks(lines, False)[0]
    assert check.holds is False
    assert "failing: 7" in check.text
