"""Tests of ``benchmarks/family_risk.py``: FR1, FR2, the reference rows and the refusals.

Spec §14.3.9. Every world built here is a tuning world (0-99); the family worlds
10000-10999 and the acceptance ranges are only named, never built: each refusal is
checked before anything is generated.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy import sparse

from insbench import make_task
from insbench.ceilings import additive_class_design
from insbench.config import resolve_knobs
from insbench.metrics import score

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
RESERVED_MESSAGE = (
    "{}: reserved worlds of v1.0 (4000-4019, 5000-5019, 10000-10999; D-157), used only by their "
    "registered acceptance tests; tune on dgp_seed 0-99"
)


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
def fr() -> ModuleType:
    return _load("family_risk")


@functools.cache
def _small_task(level: int = 2) -> Any:
    return make_task(level, n_policies=5_000, dgp_seed=0)


# --- FR1 ----------------------------------------------------------------------------------------


def test_fr1_on_a_hand_made_matrix_matches_the_closed_form(fr):
    rates = np.array(
        [
            [0.10, 0.20, 0.05, 0.30, 0.12, 0.08],
            [0.15, 0.10, 0.07, 0.20, 0.25, 0.04],
            [0.05, 0.30, 0.09, 0.10, 0.18, 0.06],
        ]
    )
    exposure = np.array([1.0, 0.5, 0.25, 1.0, 0.75, 0.4])
    scores, balances = fr.fr1_scores(rates, exposure)
    logs = np.log(rates)
    for i in range(3):
        others = [k for k in range(3) if k != i]
        prior = np.exp((logs[others[0]] + logs[others[1]]) / 2.0)
        balance = (exposure @ rates[i]) / (exposure @ prior)
        assert balances[i] == pytest.approx(balance, rel=1e-13)
        assert scores[i] == pytest.approx(score(balance * prior, rates[i], exposure), rel=1e-12)
        # The prior is balanced on the truth of world i: sum e * prediction = sum e * lambda.
        assert exposure @ (balances[i] * prior) == pytest.approx(exposure @ rates[i], rel=1e-13)
    value, median = fr.fr1_value(scores)
    assert value == pytest.approx(float(np.mean(np.maximum(scores, 0.0))))
    assert median == pytest.approx(float(np.median(scores)))


def test_fr1_value_clips_negative_scores_at_zero(fr):
    assert fr.fr1_value([-0.5, 0.2, 0.4]) == (pytest.approx(0.2), pytest.approx(0.2))


@pytest.mark.parametrize(
    "rates",
    [np.ones((1, 4)), np.array([[1.0, 2.0], [0.0, 1.0]]), np.ones((2, 3))],
)
def test_fr1_refuses_bad_input(fr, rates):
    with pytest.raises(ValueError, match="rates must"):
        fr.fr1_scores(rates, np.ones(2))


def test_fr1_lines_on_tuning_worlds(fr):
    lines = fr.fr1_lines(0, "wide", range(0, 3), 1, n_policies=2_000)
    worlds = [line for line in lines if line["kind"] == "world"]
    assert [line["dgp_seed"] for line in worlds] == [0, 1, 2]
    summary = lines[-1]
    assert summary["kind"] == "fr1"
    assert (summary["first"], summary["last"], summary["n"]) == (0, 2, 3)
    scores = [line["score"] for line in worlds]
    assert summary["fr1"] == pytest.approx(float(np.mean(np.maximum(scores, 0.0))))
    assert all(math.isfinite(line["balance"]) and line["balance"] > 0 for line in worlds)


# --- FR2 ----------------------------------------------------------------------------------------


@functools.cache
def _rows_and_dictionary(level: int = 2) -> tuple[Any, Any, Any, Any, Any]:
    fr = _load("family_risk")
    task = _small_task(level)
    train, test = task.split("random", test_size=0.2)
    knobs = resolve_knobs(level)
    rows = fr.prepare_rows(train, test)
    dictionary = fr.build_dictionary(rows.X, knobs, range(1, 5))
    return task, train, test, rows, dictionary


def test_directions_have_unit_rms_and_are_orthogonal_to_the_additive_design(fr):
    _, _, _, rows, dictionary = _rows_and_dictionary()
    design, _ = additive_class_design(rows.X)
    basis = sparse.csr_array(design)
    assert len(dictionary.directions) == len(dictionary.pairs) == 8  # PAIRS, narrow
    assert dictionary.n_rows == rows.n
    for directions in dictionary.directions:
        assert 1 <= directions.shape[1] <= 10
        rms = np.sqrt(np.mean(directions**2, axis=0))
        np.testing.assert_allclose(rms, 1.0, rtol=1e-10)
        inner = np.abs(basis.T @ directions) / math.sqrt(rows.n)
        assert inner.max() < 1e-8 * math.sqrt(rows.n)


def test_pair_selection_picks_a_planted_pair(fr):
    rng = np.random.default_rng(20261217)
    n = 40_000
    levels = rng.integers(0, 4, size=n)
    additive = sparse.csr_array(
        (np.ones(n), (np.arange(n), levels)), shape=(n, 4), dtype=np.float64
    )[:, 1:]
    directions = [rng.standard_normal((n, 3)) for _ in range(5)]
    exposure = rng.uniform(0.2, 1.0, size=n)
    eta = np.log(exposure) + math.log(0.8) + additive @ np.array([0.2, -0.1, 0.3])
    eta += directions[3] @ np.array([0.4, -0.3, 0.2])
    y = rng.poisson(np.exp(eta)).astype(np.float64)
    model = fr.fit_dictionary_model(additive, directions, y, exposure, 1)
    assert model.chosen == (3,)
    np.testing.assert_allclose(model.gamma, [0.4, -0.3, 0.2], atol=0.04)


def test_newton_refuses_after_sixty_iterations(fr, monkeypatch):
    monkeypatch.setattr(fr, "NEWTON_TOL", -1.0)  # never met
    additive = sparse.csr_array(np.eye(4)[[0, 1, 2, 3, 0, 1]])
    with pytest.raises(RuntimeError, match=r"^family dictionary: Newton did not converge in 60 "):
        fr.fit_poisson_ridge(additive, np.zeros((6, 0)), np.ones(6), np.zeros(6))


def test_family_prior_and_family_dictionary_on_a_small_task(fr):
    task, train, test, _, dictionary = _rows_and_dictionary()
    knobs = resolve_knobs(2)
    prior = fr.family_prior(train, test, knobs, range(1, 5))
    prediction = fr.family_dictionary(train, test, knobs, dictionary)
    for values in (prior, prediction):
        assert values.shape == (len(test),)
        assert np.isfinite(values).all()
        assert (values > 0).all()
        assert math.isfinite(task.evaluate(values, on=test).score)


def test_family_prior_reads_level_4_rows_with_defects(fr):
    task = _small_task(4)
    train, test = task.split("random", test_size=0.2)
    assert test.X.isna().any().any()
    prior = fr.family_prior(train, test, resolve_knobs(4), range(1, 3))
    assert prior.shape == (len(test),)
    assert np.isfinite(prior).all()
    assert (prior > 0).all()


def test_family_dictionary_refuses_a_dictionary_of_other_rows(fr):
    _, train, test, _, dictionary = _rows_and_dictionary()
    other = fr.Dictionary.empty("narrow", dictionary.n_rows + 1, range(1, 5))
    with pytest.raises(ValueError, match="build it on the task's rows"):
        fr.family_dictionary(train, test, resolve_knobs(2), other)
    with pytest.raises(ValueError, match="the dictionary is for 'narrow'"):
        fr.family_dictionary(train, test, resolve_knobs(2, {"world_structure": "wide"}), dictionary)


def test_pair_lists(fr):
    from insbench.components import inter

    assert fr.pair_list("narrow") == tuple(inter.PAIRS)
    assert fr.pair_list("wide") == tuple(inter.WIDE_PAIRS)
    assert len(fr.pair_list("wide")) == 35


# --- refusals -------------------------------------------------------------------------------------


def test_the_reserved_message_is_that_of_score_table(fr):
    score_table = _load("score_table")
    with pytest.raises(ValueError, match="reserved worlds") as expected:
        score_table.check_reserved(None, [4000])
    with pytest.raises(ValueError, match="reserved worlds") as actual:
        fr.check_reserved([4000])
    assert str(actual.value) == str(expected.value) == RESERVED_MESSAGE.format(4000)


@pytest.mark.parametrize("function", ["family_prior", "build_dictionary"])
@pytest.mark.parametrize(
    ("world", "message"),
    [
        (10500, RESERVED_MESSAGE.format(10500)),
        (5001, RESERVED_MESSAGE.format(5001)),
        (2005, "2005: pre-registered acceptance worlds (1000-1019, 2000-2019, 3000-3019"),
    ],
)
def test_reference_rows_refuse_reserved_and_acceptance_worlds(fr, function, world, message):
    _, train, test, rows, _ = _rows_and_dictionary()
    knobs = resolve_knobs(2)
    call = (
        (lambda: fr.family_prior(train, test, knobs, [1, world]))
        if function == "family_prior"
        else (lambda: fr.build_dictionary(rows.X, knobs, [1, world]))
    )
    with pytest.raises(ValueError, match=f"^{world}: ") as error:
        call()
    assert str(error.value).startswith(message)


@pytest.mark.parametrize("command", ["fr1", "fr2"])
@pytest.mark.parametrize(
    ("first", "last", "message"),
    [
        (4000, 4000, RESERVED_MESSAGE.format(4000)),
        (10000, 10001, RESERVED_MESSAGE.format("10000, 10001")),
        (1000, 1000, "1000: pre-registered acceptance worlds (1000-1019, 2000-2019, 3000-3019; "),
        (3019, 3019, "3019: pre-registered acceptance worlds"),
        (99, 100, "100: {command} runs on the tuning worlds 0-99 only (spec §14.3.8)"),
    ],
)
def test_fr1_and_fr2_refuse_worlds_outside_0_to_99(
    fr, tmp_path, capsys, command, first, last, message
):
    path = tmp_path / "out.jsonl"
    status = fr.main([command, str(path), "--first", str(first), "--last", str(last)])
    assert status == 2
    assert capsys.readouterr().err.startswith(f"error: {message.format(command=command)}")
    assert not path.exists()


def test_fr2_refuses_a_task_world_among_the_dictionary_worlds(fr, tmp_path, capsys):
    path = tmp_path / "out.jsonl"
    status = fr.main(["fr2", str(path), "--first", "15", "--last", "25"])
    assert status == 2
    assert capsys.readouterr().err.startswith(
        "error: 20, 21, 22, 23, 24, ...: task worlds among the dictionary worlds"
    )
    assert not path.exists()


def test_fr1_lines_refuse_family_worlds_outside_confirm(fr):
    with pytest.raises(ValueError, match=r"^10000: reserved worlds of v1\.0"):
        fr.fr1_lines(0, "narrow", [10000], 1)
    with pytest.raises(ValueError, match="exactly the worlds 10000-10999"):
        fr.fr1_lines(0, "narrow", [0, 1], 1, family=True)


@pytest.mark.parametrize("command", ["confirm", "mark"])
@pytest.mark.parametrize("number", ["D-999", "D-174", "D-17", "174"])
def test_confirm_and_mark_need_the_registration_entry(fr, tmp_path, capsys, command, number):
    # D-174 has a heading in docs/decisions.md but is not the registration entry (numbered
    # from FIRST_REGISTRATION on); D-999 does not exist (yet).
    path = tmp_path / "out.jsonl"
    if command == "confirm":
        argv = ["confirm", str(path), "--registered", number]
    else:
        argv = ["mark", "--confirm", str(path), "--scores", str(path), "--rows", str(path)]
        argv += ["--registered", number, "--rules", str(tmp_path / "rules.json")]
    assert fr.main(argv) == 2
    assert capsys.readouterr().err == (
        f"error: {command} needs the registration entry {number} in docs/decisions.md "
        "(spec §14.2.11, step 5)\n"
    )
    assert not path.exists()


def test_registration_entry_detection(fr, tmp_path):
    log = tmp_path / "decisions.md"
    log.write_text(
        "# Decisions\n\n## D-230: Registration of the wide family\n\nD-174 step 5: commit abc.\n"
        "\n## D-231 Something else\n\nNo reference here.\n",
        encoding="utf-8",
    )
    with log.open("a", encoding="utf-8") as handle:  # an entry of the tools registers nothing
        handle.write("\n## D-232: Tools of the tuning procedure\n\nD-174 step 1.\n")
        handle.write("\n## D-233: The unregistered worlds of the registry\n\nD-174 step 1.\n")
    fr.check_registration("confirm", "D-230", log)
    for number in ("D-231", "D-232", "D-233", "D-23", "D-2300"):
        with pytest.raises(ValueError, match=f"confirm needs the registration entry {number} "):
            fr.check_registration("confirm", number, log)


def test_confirm_resumes_after_an_interruption_without_losing_w5(fr, tmp_path, monkeypatch):
    # The family worlds are never built here: `fr1_lines` is replaced by a stub.
    log = tmp_path / "decisions.md"
    log.write_text("## D-230: Registration of the wide family\n\nD-174 step 5.\n", encoding="utf-8")
    calls: list[int] = []

    def lines(level: int, structure: str, worlds: Any, workers: int, *, family: bool) -> Any:
        assert family
        assert tuple(worlds) == tuple(range(10000, 11000))
        calls.append(level)
        head = {"level": level, "structure": structure, **fr.stamp()}
        world = {"kind": "world", **head, "dgp_seed": 10000, "score": None}
        total = {"kind": "fr1", **head, "first": 10000, "last": 10999, "n": 999, "fr1": 0.5}
        return [world, {**total, "world_errors": [10000]}]

    monkeypatch.setattr(fr, "fr1_lines", lines)
    path = tmp_path / "confirm.jsonl"
    assert fr.run_confirm(str(path), "D-230", 1, decisions=log) == 3 * 5
    kinds = [x["kind"] for x in fr.read_lines(path)]
    assert kinds == ["world", "world_error", "fr1"] * 5
    # Cut after the W5 line of level 4: that level alone is computed again.
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    calls.clear()
    assert fr.run_confirm(str(path), "D-230", 1, decisions=log) == 3
    assert calls == [4]
    assert fr.run_confirm(str(path), "D-230", 1, decisions=log) == 0
    errors = {x["level"]: x["dgp_seeds"] for x in fr.read_lines(path) if x["kind"] == "world_error"}
    assert errors == {level: [10000] for level in range(5)}


def test_mark_writes_a_cell_once(fr, tmp_path):
    rules = tmp_path / "rules.json"
    cells = {label: {"family_informative": None} for label in fr.CELLS}
    rules.write_text(json.dumps({"schema": 1, "cells": cells}), encoding="utf-8")
    values = {label: label != "L0" for label in fr.CELLS}
    fr.write_marks(rules, values)
    written = rules.read_text(encoding="utf-8")
    assert written == fr.canonical_json(json.loads(written))
    assert json.loads(written)["cells"]["L3"] == {"family_informative": True}
    with pytest.raises(ValueError, match="is set once") as error:
        fr.write_marks(rules, values)
    assert str(error.value) == "family_informative is set once; cell 'L0' already has it"


# --- S_ref, the rules and the summary -------------------------------------------------------------


def _score_rows(level: int, structure: str, values: dict[str, float]) -> list[dict[str, Any]]:
    overrides = "{}" if structure == "narrow" else json.dumps({"world_structure": structure})
    return [
        {"level": level, "dgp_seed": w, "seed": 0, "overrides": overrides, **values}
        for w in range(20)
    ]


def test_s_ref_takes_the_best_baseline_of_the_level(fr):
    rows = _score_rows(2, "wide", {"PoissonGLM": 0.5, "PoissonGAM": -0.2, "LightGBMPoisson": 0.7})
    rows += _score_rows(2, "narrow", {"PoissonGLM": 0.9, "PoissonGAM": 0.1, "LightGBMPoisson": 0.2})
    rows += _score_rows(3, "wide", {"PoissonGLM": 0.3, "PoissonGAM": 0.2, "PoissonGLMM": 0.8})
    assert fr.s_ref(rows, 2, "wide", range(20)) == (pytest.approx(0.7), "LightGBMPoisson", 20)
    assert fr.s_ref(rows, 2, "narrow", range(20))[:2] == (pytest.approx(0.9), "PoissonGLM")
    assert fr.s_ref(rows, 3, "wide", range(20))[:2] == (pytest.approx(0.8), "PoissonGLMM")
    rows[0]["LightGBMPoisson"] = math.nan  # a failed fit counts as 0
    assert fr.s_ref(rows, 2, "wide", range(20))[0] == pytest.approx(0.7 * 19 / 20)


def test_marks_from_the_three_inputs(fr):
    confirm = [
        {
            "kind": "fr1",
            "level": level,
            "structure": fr.cell_structure(level),
            "first": 10000,
            "fr1": 0.5 if level == 0 else 0.75,
        }
        for level in fr.LEVELS
    ]
    scores: list[dict[str, Any]] = []
    for level in fr.LEVELS:
        scores += _score_rows(
            level,
            fr.cell_structure(level),
            {"PoissonGLM": 0.8, "PoissonGAM": 0.8, "LightGBMPoisson": 0.8, "PoissonGLMM": 0.8},
        )
    rows = []
    for label in fr.CELLS:
        for world in range(1, 9):
            task = f"{label}-O{world:02d}"
            rows.append({"row": "family-dictionary", "task": task, "score": 0.7})
            for name in fr.ROW_BASELINES:
                rows.append({"row": name, "task": task, "score": 0.75})
            rows.append({"row": "family-dictionary", "task": f"{label}-H{world:02d}", "score": 1})
    values = fr.marks(confirm, scores, rows)
    # Level 0: FR1 0.5 <= 0.8 - 0.08 and FR2 = 0.7 - 0.75 <= -0.02: not informative.
    assert values == {label: label != "L0" for label in fr.CELLS}


def test_summary_prints_the_tables(fr, tmp_path):
    fr1 = tmp_path / "fr1.jsonl"
    fr2 = tmp_path / "fr2.jsonl"
    scores = tmp_path / "scores.jsonl"
    worlds = [
        {
            "kind": "world",
            "level": 2,
            "structure": "wide",
            "dgp_seed": w,
            "score": 0.6,
            "balance": 1.0,
        }
        for w in range(3)
    ]
    head = {"kind": "fr1", "level": 2, "structure": "wide", "first": 0, "last": 2, "n": 3}
    fr1.write_text(
        "\n".join(json.dumps(x) for x in [*worlds, {**head, "fr1": 0.6, "median": 0.6}]) + "\n"
    )
    task = {"kind": "task", "level": 2, "structure": "wide", "score_dict": 0.9}
    tasks = [json.dumps({**task, "dgp_seed": w}) for w in range(20)]
    fr2.write_text("\n".join(tasks) + "\n")
    rows = _score_rows(2, "wide", {"PoissonGLM": 0.5, "PoissonGAM": 0.6, "LightGBMPoisson": 0.85})
    scores.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    text = fr.summary(str(fr1), str(fr2), str(scores))
    assert "| 2 | wide | 0-2 | 3 | 0.6000 | 0.6000 | 0.000 | 0.8500 (LightGBMPoisson) |" in text
    assert "| 0.7700 | holds |" in text
    assert "| 0.9000 | 0.8500 (LightGBMPoisson) | 0.0500 | fails |" in text
    assert "| L4T | 4 |" in text
    assert "not the protocol k" not in text
    fr2.write_text("".join(json.dumps({**json.loads(t), "k": 5}) + "\n" for t in tasks))
    assert "**not the protocol k**: [5] directions" in fr.summary(str(fr1), str(fr2), str(scores))


def test_summary_leaves_the_verdict_open_without_every_task(fr, tmp_path):
    fr1, fr2, scores = (tmp_path / f"{name}.jsonl" for name in ("fr1", "fr2", "scores"))
    line = {"kind": "fr1", "level": 2, "structure": "wide", "first": 0, "last": 99, "n": 100}
    fr1.write_text(json.dumps({**line, "fr1": 0.1, "median": 0.1}) + "\n")
    task = {"kind": "task", "level": 2, "structure": "wide", "score_dict": 0.1}
    fr2.write_text("".join(json.dumps({**task, "dgp_seed": w}) + "\n" for w in range(3)))
    rows = _score_rows(2, "wide", {"PoissonGLM": 0.5, "PoissonGAM": 0.6, "LightGBMPoisson": 0.85})
    scores.write_text("".join(json.dumps(x) + "\n" for x in rows[:19]))
    text = fr.summary(str(fr1), str(fr2), [str(scores)])
    assert "| 0.8500 (LightGBMPoisson) | 0.7700 | — (S_ref incomplete) |" in text
    assert "| -0.7500 | — (3 of 20 tasks) |" in text
    assert "| 0.8500 (LightGBMPoisson) | 0.7700 | worlds 19 |" in text
    with pytest.raises(ValueError, match=r"mark needs|no S_ref for level 0"):
        fr.marks([{**line, "level": 0, "first": 10000, "fr1": 0.1}], rows[:19], [])


def test_s_ref_ignores_lines_that_belong_to_no_task(fr):
    values = {"PoissonGLM": 0.5, "PoissonGAM": 0.6, "LightGBMPoisson": 0.7}
    rows = _score_rows(2, "wide", values)
    ceilings = [{k: v for k, v in r.items() if k not in values} for r in rows]
    other = [{**r, "LightGBMPoisson": 0.99} for r in rows]
    for r in other:
        r["overrides"] = json.dumps({"world_structure": "wide", "trend": 0.1})
    seeds = [{**r, "LightGBMPoisson": 0.99, "seed": 1} for r in rows]
    expected = (pytest.approx(0.7), "LightGBMPoisson", 20)
    # A --ceilings-only line after the fitted one, another override or another seed: no effect.
    assert fr.s_ref([*rows, *ceilings, *other, *seeds], 2, "wide", range(20)) == expected
    assert fr.structure_of(other[0]) is None
    assert fr.s_ref_gaps(rows, 2, "wide", range(20)) == []
    del rows[3]["PoissonGAM"]
    assert fr.s_ref_gaps(rows, 2, "wide", range(20)) == ["PoissonGAM in worlds 3"]


def test_s_ref_of_the_out_of_time_cell(fr):
    rows = _score_rows(4, "wide", {"PoissonGLM": 0.8, "PoissonGLMM": 0.9})
    for r in rows:
        models = {
            name: {"out_of_time": {"score": value}}
            for name, value in {
                "PoissonGLM": 0.2,
                "PoissonGAM": 0.3,
                "LightGBMPoisson": -0.5,
                "PoissonGLMM": 0.4,
            }.items()
        }
        r["level4"] = {"models": models, "oracle_ok": True}
    assert fr.s_ref(rows, 4, "wide", range(20), "out_of_time") == (
        pytest.approx(0.4),
        "PoissonGLMM",
        20,
    )
    assert "| L4T | wide | 20 |" in fr.s_ref_table(rows)
    with pytest.raises(ValueError, match="split must be one of"):
        fr.s_ref(rows, 4, "wide", range(20), "time")


# --- output files, processes, the PCA line --------------------------------------------------------


def test_files_survive_an_interrupted_write(fr, tmp_path, capsys):
    path = tmp_path / "lines.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": 3', encoding="utf-8")
    assert fr.read_lines(path) == [{"a": 1}, {"a": 2}]
    assert fr.append_lines(path, [{"a": 4}]) == 1
    assert "cut an incomplete last line" in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == '{"a": 1}\n{"a": 2}\n{"a": 4}\n'
    path.write_text('{"a": 1}\n{"a": 2}', encoding="utf-8")  # complete but for its newline
    fr.append_lines(path, [{"a": 3}])
    assert [line["a"] for line in fr.read_lines(path)] == [1, 2, 3]
    path.write_text('{"a": 1}\nnot json\n{"a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2: not a JSON line"):
        fr.read_lines(path)


def _reciprocal(x: int) -> float:
    return 1 / x


def _die(x: int) -> None:
    os._exit(x)


@pytest.mark.parametrize("workers", [1, 2])
def test_a_failed_job_keeps_the_others(fr, workers, capsys):
    results = {}

    def consume() -> None:
        for job, value in fr.run_jobs(_reciprocal, [1, 0, 2], workers):
            results[job] = value

    with pytest.raises(RuntimeError, match=r"1 of 3 jobs failed; .*0: ZeroDivisionError"):
        consume()
    assert results == {1: 1.0, 2: 0.5}
    assert "failed: 0: ZeroDivisionError" in capsys.readouterr().err


def test_a_dead_worker_is_reported_and_does_not_hang(fr):
    with pytest.raises(RuntimeError, match=r"a worker process died .* run the same command again"):
        list(fr.run_jobs(_die, [3, 4], 2))


def test_lines_name_the_constants_and_other_constants_are_refused(fr, tmp_path, monkeypatch):
    path = tmp_path / "fr1.jsonl"
    argv = ["fr1", str(path), "--levels", "1", "--structure", "wide", "--last", "2"]
    argv += ["--n-policies", "1000"]
    assert fr.main(argv) == 0
    lines = fr.read_lines(path)
    assert {line["constants"] for line in lines} == {fr.constants_key()}
    assert {line["forms"] for line in lines} == {False}
    before = path.read_bytes()
    assert fr.main(argv) == 0  # nothing left to compute
    monkeypatch.setattr(fr.inter_module, "_WIDE_FORMS", True)
    assert fr.main([*argv[:-2], "--n-policies", "1100"]) == 2
    monkeypatch.setattr(fr.inter_module, "_WIDE_FORMS", False)
    monkeypatch.setattr(fr.nonlin_module, "NU_MIN", 0.3)
    assert fr.main([*argv[:-2], "--n-policies", "1100"]) == 2
    assert path.read_bytes() == before


def test_pca_line_matches_a_direct_computation(fr):
    worlds = range(0, 6)
    line = fr.pca_line(2, "wide", worlds, 1, n_policies=400, ks=(2, 4, 40))
    common = fr.common_sample(2, "wide", 400)
    fr._set_common(common)
    rates = np.vstack([fr.world_rates((2, "wide", w))[1] for w in worlds])
    fr._set_common(None)
    design, _ = additive_class_design(common.X)
    dense = np.asarray(sparse.csr_array(design).toarray(), dtype=np.float64)
    root = np.sqrt(common.exposure)
    logs = np.log(rates)
    coef = np.linalg.lstsq(root[:, None] * dense, (root[:, None] * logs.T), rcond=1e-10)[0]
    residuals = logs - (dense @ coef).T
    assert line["columns"] == dense.shape[1]
    assert set(line["by_k"]) == {"2", "4"}  # 40 directions need more than 6 worlds
    values = {}
    for k in (2, 4):
        ceilings = []
        for i in range(len(worlds)):
            right = np.linalg.svd(np.delete(residuals, i, axis=0), full_matrices=False)[2]
            extended = sparse.csr_array(np.hstack([dense, right[:k].T]))
            rate = fr.kl_projection(extended, rates[i], common.exposure).rate
            ceilings.append(score(rate, rates[i], common.exposure))
        values[k] = np.mean(ceilings) - (dense.shape[1] + k) * fr.PCA_COST
        assert line["by_k"][str(k)] == pytest.approx(values[k], abs=1e-6)
    assert line["fr2_pca"] == pytest.approx(max(values.values()), abs=1e-6)
    with pytest.raises(ValueError, match="needs more than 2 worlds"):
        fr.pca_line(2, "wide", range(0, 2), 1, n_policies=400, ks=(2,))


def test_a_failed_task_does_not_block_the_pca_line(fr, tmp_path, monkeypatch, capsys):
    def fail(job: Any) -> None:
        raise RuntimeError("the ridge fit did not converge")

    monkeypatch.setattr(fr, "fr2_task", fail)
    path = tmp_path / "fr2.jsonl"
    argv = ["fr2", str(path), "--levels", "1", "--structure", "wide", "--last", "0", "--pca"]
    assert fr.main([*argv, "--pca-worlds", "0-11", "--n-policies", "1000"]) == 1
    assert "the ridge fit did not converge" in capsys.readouterr().err
    assert [line["kind"] for line in fr.read_lines(path)] == ["pca"]
