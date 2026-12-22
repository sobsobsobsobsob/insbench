"""Tests of ``--override KEY=VALUE`` on the five benchmark tools (spec §14.3.8).

Only tuning worlds are built, at small sizes; every refusal is checked before anything is
generated or written.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from insbench.config import KNOB_NAMES

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
LOGNORMAL = ("--override", "severity_family=lognormal")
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


@pytest.mark.parametrize("name", ["score_table", "drift_table", "realism"])
def test_parse_override(name):
    parse = _load(name).parse_override
    assert parse("severity_family=lognormal") == ("severity_family", "lognormal")
    assert parse('severity_family="lognormal"') == ("severity_family", "lognormal")
    assert parse("signal_strength=0.5") == ("signal_strength", 0.5)
    assert parse("n_interactions=3") == ("n_interactions", 3)
    assert parse("missing_mechanism=MNAR") == ("missing_mechanism", "MNAR")
    for text in ("severity_family", "no_such_knob=1", "=lognormal"):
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
    args = module.parse_args([*_run_argv(name), *LOGNORMAL, "--override", "frailty_var=0.5"])
    assert args.overrides == {"severity_family": "lognormal", "frailty_var": 0.5}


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
    args = score_table.parse_args([*argv, *LOGNORMAL])
    assert args.overrides == {"signal_strength": 0.45, "severity_family": "lognormal"}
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
    level4_tuning.check_extra({"severity_family": "lognormal"})


def test_level4_tuning_lines_gain_overrides_only_with_override():
    level4_tuning = _load("level4_tuning")
    plain = level4_tuning.screen_identity(0, 0, 0, 1_000)
    assert "overrides" not in plain
    line = level4_tuning.screen_identity(0, 0, 0, 1_000, {"severity_family": "lognormal"})
    assert line["overrides"] == '{"severity_family": "lognormal"}'
    assert line["knobs"]["severity_family"] == "lognormal"
    twin = level4_tuning.confirm_identity(
        None, 0, 0, 1_000, level4_tuning.CLEAN, "random", "Null", {"severity_family": "lognormal"}
    )
    assert twin["knobs"]["severity_family"] == "lognormal"
    assert twin["knobs"]["missing_rate"] == 0.0


def test_drift_table_rows_carry_the_override():
    drift_table = _load("drift_table")
    row = drift_table.row_identity(0, 0, "F", seed=0, overrides={"severity_family": "lognormal"})
    assert json.loads(row["overrides"])["severity_family"] == "lognormal"
    assert row["knobs"]["severity_family"] == "lognormal"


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
    command = [*(part.format(path=path) for part in argv), *LOGNORMAL]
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
        _load("realism").main(["run", str(path), *argv, *LOGNORMAL])
    assert exit_info.value.code == 2
    assert not path.exists()


@pytest.mark.parametrize("name", ["score_table", "learning_curves", "drift_table"])
@pytest.mark.parametrize("world", ["1015", "2000", "3019"])
@pytest.mark.parametrize("seed", [[], ["--seed", "0"]])
def test_acceptance_worlds_are_refused_with_override(tmp_path, capsys, name, world, seed):
    # The protocol modes of v0.1-v0.4 run without --override only (spec §14.14.1).
    path = tmp_path / "out.jsonl"
    argv = ["run", str(path), "--levels", "2", "--first", world, "--last", world, *seed]
    assert _load(name).main([*argv, *LOGNORMAL]) == 2
    assert "pre-registered" in capsys.readouterr().err
    assert not path.exists()


def test_realism_rows_gain_the_override(tmp_path):
    realism = _load("realism")
    path = tmp_path / "realism.jsonl"
    overrides = {"severity_family": "lognormal"}
    count = realism.run(str(path), [0], ["default"], [0], 2_000, 1, seed=0, overrides=overrides)
    assert count == 1
    row = json.loads(path.read_text().splitlines()[0])
    assert json.loads(row["overrides"]) == overrides
    assert realism.run(str(path), [0], ["default"], [0], 2_000, 1, seed=0) == 1  # another task


def test_score_table_rows_gain_the_override(tmp_path):
    score_table = _load("score_table")
    path = tmp_path / "scores.jsonl"
    argv = ["run", str(path), "--levels", "0", "--first", "0", "--last", "0", "--seed", "0"]
    assert score_table.main([*argv, "--ceilings-only", *LOGNORMAL]) == 0
    row = json.loads(path.read_text().splitlines()[0])
    assert row["overrides"] == '{"severity_family": "lognormal"}'
    assert row["knobs"]["severity_family"] == "lognormal"
