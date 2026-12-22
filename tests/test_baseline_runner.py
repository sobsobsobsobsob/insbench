"""The reference rows of the leaderboard (`leaderboard.baselines.run`; D-170, D-182).

The fast tests use ``suite-tiny`` and one world of the family for each family row. `PoissonGLMM`
runs at levels 0-2 only: at levels 3 and 4 it needs minutes on the 1,600 policies of a task,
whose 2,000 postcodes hold hardly any claim, and the flat GAM refuses such data. The slow test
runs every row on every task of ``suite-practice``.
"""

import dataclasses
import functools
import hashlib
import importlib
import importlib.util
import json
import math
import re
import shutil
import statistics
import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from insbench.baselines import GammaGLM, LightGBMPoisson, LightGBMTweedie, PoissonGLM
from insbench.components import WorldError
from insbench.config import resolve_knobs
from insbench.suite import get_suite, load_part, open_task, read_submission, score_submission
from insbench.suite._build import build_suite, truth_table
from insbench.suite._keys import PRACTICE_KEY
from insbench.suite._manifest import read_manifest
from insbench.suite._submission import SubmissionError
from insbench.world import build_world
from tests.suite.test_build import tiny_build

if importlib.util.find_spec("leaderboard") is None:
    pytest.skip("no leaderboard/ (source distribution)", allow_module_level=True)
for package in ("statsmodels", "patsy", "lightgbm"):
    pytest.importorskip(package)

run = importlib.import_module("leaderboard.baselines.run")

ROOT = Path(__file__).resolve().parents[1]
TINY = "suite-tiny"
MINUS = "\N{MINUS SIGN}"
FAMILY = run.Family(prior_worlds=(1,), dictionary_worlds=(3,))
SMALL = ("L0-O01", "L0-H01", "L2-O01", "L2-H01")
LATE = ("L4T-O01", "L4T-H01")
NAMES = (
    "baseline-null",
    "baseline-glm",
    "baseline-gam",
    "baseline-lightgbm",
    "baseline-glmm",
    "family-prior",
    "family-dictionary",
)
NOT_GLMM = tuple(name for name in NAMES if name != "baseline-glmm")
TARGETS_OF = {
    "baseline-null": {"frequency", "severity", "pure_premium"},
    "baseline-glm": {"frequency", "severity", "pure_premium"},
    "baseline-gam": {"frequency"},
    "baseline-lightgbm": {"frequency", "pure_premium"},
    "baseline-glmm": {"frequency"},
    "family-prior": {"frequency"},
    "family-dictionary": {"frequency"},
}


def digests(out: Path) -> dict[str, str]:
    """SHA-256 of every prediction file of an output directory."""
    folder = out / "submissions"
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.glob("*/*.npy"))
    }


def values(out: Path, name: str, task: str, target: str) -> np.ndarray:
    return np.load(out / "submissions" / name / f"{task}.{target}.npy")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tiny_build(tmp_path_factory).root


@pytest.fixture(scope="module")
def made(tiny: Path, tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """Every row on two cells, all but the GLMM out of time at level 4, packed and scored."""
    out = tmp_path_factory.mktemp("rows") / "out"
    first = run.fit(out, suite=TINY, suite_dir=tiny, tasks=SMALL, family=FAMILY)
    late = run.fit(
        out,
        suite=TINY,
        suite_dir=tiny,
        tasks=LATE,
        names=NOT_GLMM,
        family=FAMILY,
        null_for_refused=True,
    )
    paths = run.finalize(out, suite_dir=tiny)
    scores = run.score(out, suite_dir=tiny)
    return SimpleNamespace(out=out, first=first, late=late, paths=paths, scores=scores)


@pytest.fixture(scope="module")
def truths(tiny: Path) -> Callable[[str], Any]:
    """The truth tables of ``suite-tiny``, each made once."""
    manifest, definition = read_manifest(TINY, root=tiny), get_suite(TINY)
    return functools.cache(lambda task: truth_table(definition.task(task), manifest))


@pytest.fixture
def copied(made: SimpleNamespace, tmp_path: Path) -> Path:
    """A copy of the output directory that a test may change."""
    return Path(shutil.copytree(made.out, tmp_path / "copied"))


@pytest.fixture
def no_fit(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Make every fit an error."""

    def refuse(*arguments: object, **options: object) -> None:
        raise AssertionError("nothing should be fitted here")

    monkeypatch.setattr(run, "fit_entry", refuse)
    return refuse


# --- the rows ---------------------------------------------------------------------------------


def test_the_seven_rows_and_their_targets() -> None:
    assert tuple(run.entries()) == NAMES
    assert {name: set(entry.models) for name, entry in run.entries().items()} == TARGETS_OF
    module = run.family_risk()
    assert set(module.ROW_BASELINES) | {module.DICTIONARY_ROW} <= set(NAMES)
    for name, model in module.ROW_BASELINES.items():  # the baselines of S_ref (spec §14.3.4)
        assert run.entries()[name].models["frequency"][0].startswith(f"{model}(")


def test_the_family_rows_use_the_worlds_of_the_tool() -> None:
    module, family = run.family_risk(), run.Family()
    assert family.prior_worlds == tuple(module.FR1_WORLDS) == tuple(range(100))
    assert family.dictionary_worlds == tuple(module.DICTIONARY_WORLDS)


@pytest.mark.parametrize("name", NAMES)
def test_declarations(name: str) -> None:
    told = run.declarations(name)
    assert {key for key, value in told.items() if value} == (
        {"uses_generator_code", "uses_other_worlds"} if name.startswith("family-") else set()
    )


@pytest.mark.parametrize("name", NAMES)
def test_descriptions_fit_the_format(name: str) -> None:
    versions = dict.fromkeys(("insbench", *run.PACKAGES), "10.20.30rc40.post5")
    refused = [f"L4T-H{w:02d}.pure_premium" for w in range(1, 13)]
    text = run.description(name, run.Family(), versions, refused)
    assert len(text) <= 1000
    assert text.isprintable()
    assert "L4T-H05.pure_premium, ..." in text
    assert "Null where the fit was refused" not in run.description(name, run.Family(), versions)


def test_the_description_names_every_hyperparameter() -> None:
    versions = dict.fromkeys(("insbench", *run.PACKAGES), "1.0")
    text = run.description("baseline-lightgbm", run.Family(), versions)
    for model in (LightGBMPoisson(), LightGBMTweedie()):
        for key, value in model.hyperparameters.items():
            assert f"{key} {value}" in text


# --- the parts a model sees -------------------------------------------------------------------


@pytest.mark.parametrize("label", ["L2-O01", "L4T-O01"])
def test_parts_from_files_and_from_the_public_interface_are_equal(tiny: Path, label: str) -> None:
    spec = get_suite(TINY).task(label)
    files, generated = run.read_parts(spec, tiny), run.read_parts(spec, None)
    assert files[0] == generated[0]
    assert files[1] == generated[1]
    assert files[0].claim_count is not None
    for _, test in (files, generated):  # no label of an open test part reaches a model
        assert test.claim_count is None
        assert test.claims is None


def test_default_tasks(tiny: Path, tmp_path: Path) -> None:
    definition = get_suite(TINY)
    everything = [spec.task for spec in definition.tasks]
    chosen = [spec.task for spec in run.select_tasks(definition, tiny, None)]
    assert chosen == everything
    chosen = [spec.task for spec in run.select_tasks(definition, None, None)]
    assert chosen == [label for label in everything if "-O" in label]
    chosen = [spec.task for spec in run.select_tasks(definition, tiny, ["L2-H01", "L0-O01"])]
    assert chosen == ["L0-O01", "L2-H01"]
    with pytest.raises(ValueError, match="task L2-H01 is hidden: it needs the files"):
        run.select_tasks(definition, None, ["L2-H01"])
    with pytest.raises(ValueError, match="unknown task 'L9-O01'"):
        run.select_tasks(definition, tiny, ["L9-O01"])
    with pytest.raises(ValueError, match="holds no task folder of suite-tiny"):
        run.select_tasks(definition, tmp_path, None)


# --- predictions ------------------------------------------------------------------------------


@pytest.mark.parametrize("label", ["L0-H01", "L2-O01"])
def test_the_baselines_are_those_of_the_library(
    made: SimpleNamespace, tiny: Path, label: str
) -> None:
    train, test = load_part(tiny, label, "train"), load_part(tiny, label, "test")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frequency = PoissonGLM().fit(train).predict(test)
        severity = GammaGLM().fit(train).predict(test)
    expected = {
        ("baseline-glm", "frequency"): frequency,
        ("baseline-glm", "severity"): severity,
        ("baseline-glm", "pure_premium"): frequency * severity,
        ("baseline-lightgbm", "frequency"): LightGBMPoisson().fit(train).predict(test),
        ("baseline-lightgbm", "pure_premium"): LightGBMTweedie().fit(train).predict(test),
    }
    for (name, target), prediction in expected.items():
        assert np.array_equal(
            values(made.out, name, label, target), prediction.astype(np.float32)
        ), (name, target)
    assert np.unique(values(made.out, "baseline-null", label, "frequency")).size == 1


def test_the_family_rows_are_those_of_the_tool(made: SimpleNamespace, tiny: Path) -> None:
    # The tool on its own, which builds its worlds itself instead of reading them from the cache;
    # L4T has data defects, codes, interactions and a test part that is later in time.
    module, label = run.family_risk(), "L4T-H01"
    assert module.build_world is build_world
    train, test = load_part(tiny, label, "train"), load_part(tiny, label, "test")
    spec = get_suite(TINY).task(label)
    knobs = resolve_knobs(spec.level, dict(spec.overrides))
    prior = module.family_prior(train, test, knobs, FAMILY.prior_worlds)
    assert np.array_equal(
        values(made.out, "family-prior", label, "frequency"), prior.astype(np.float32)
    )
    rows = module.prepare_rows(train, test).X
    dictionary = module.build_dictionary(rows, knobs, FAMILY.dictionary_worlds)
    model = module.family_dictionary(train, test, knobs, dictionary)
    assert np.array_equal(
        values(made.out, "family-dictionary", label, "frequency"), model.astype(np.float32)
    )


def test_the_dictionary_without_interactions(made: SimpleNamespace, tiny: Path) -> None:
    # At levels 0 and 1 FR2 is the ridge additive GLM (spec §14.3.3), by the path of ``fr2_task``.
    module, label = run.family_risk(), "L0-H01"
    rows = module.prepare_rows(load_part(tiny, label, "train"), load_part(tiny, label, "test"))
    knobs = resolve_knobs(0)
    dictionary = module.cached_dictionary(rows, knobs, FAMILY.dictionary_worlds)
    prediction, model = module.dictionary_prediction(rows, knobs, dictionary)
    assert list(model.chosen) == []
    assert np.array_equal(
        values(made.out, "family-dictionary", label, "frequency"), prediction.astype(np.float32)
    )
    assert module._DICTIONARY_CACHE == {}  # the runner keeps no dictionary in memory


def test_two_runs_give_the_same_files(made: SimpleNamespace, tiny: Path, tmp_path: Path) -> None:
    # From the public interface instead of the files, and in two processes.
    out = tmp_path / "again"
    records = run.fit(out, suite=TINY, tasks=["L0-O01", "L2-O01"], family=FAMILY, workers=2)
    assert {record["source"] for record in records} == {"open_task"}
    first, second = digests(made.out), digests(out)
    assert len(second) == 2 * sum(map(len, TARGETS_OF.values()))
    assert second.items() <= first.items()


def test_records(made: SimpleNamespace) -> None:
    assert len(made.first) == len(SMALL) * len(NAMES)
    assert len(made.late) == len(LATE) * len(NOT_GLMM)
    for record in made.first + made.late:
        assert record["peak_rss_mb"] is None or record["peak_rss_mb"] > 0.0
        for made_file in record["files"].values():
            assert made_file["seconds"] >= 0.0
            assert made_file["cpu_seconds"] >= 0.0
    table = run.cost_table(made.out, get_suite(TINY))
    assert table.count("\n") == 1 + 2 * len(NAMES) + len(NOT_GLMM)
    assert "| L4T | family-prior | 2 |" in table


def test_predictions_are_clipped_to_the_format() -> None:
    clipped, count = run._in_range(np.array([1e-30, 0.1, 1e9]), "frequency")
    assert clipped.tolist() == [1e-9, 0.1, 1e3]
    assert count == 2
    clipped, count = run._in_range(np.array([1e-30, 0.1, 1e9]), "severity")
    assert clipped.tolist() == [1e-6, 0.1, 1e9]
    assert count == 1
    with pytest.raises(ValueError, match="NaN or infinite"):
        run._in_range(np.array([0.1, math.nan]), "frequency")


# --- resuming ---------------------------------------------------------------------------------


def test_a_finished_run_does_nothing(made: SimpleNamespace, tiny: Path, no_fit: object) -> None:
    assert run.fit(made.out, suite=TINY, suite_dir=tiny, tasks=SMALL, family=FAMILY) == []


@pytest.mark.parametrize("damage", ["missing", "changed", "no record"])
def test_only_what_is_missing_is_fitted_again(copied: Path, tiny: Path, damage: str) -> None:
    before = digests(copied)
    path = copied / "submissions" / "baseline-glm" / "L2-H01.severity.npy"
    if damage == "missing":
        path.unlink()
    elif damage == "changed":
        path.write_bytes(path.read_bytes()[:-4] + b"\0\0\0\0")
    else:
        (copied / "records" / "baseline-glm" / "L2-H01.json").unlink()
    records = run.fit(copied, suite=TINY, suite_dir=tiny, tasks=SMALL, family=FAMILY)
    assert [(record["entry"], record["task"]) for record in records] == [("baseline-glm", "L2-H01")]
    assert digests(copied) == before


def test_the_data_key(tiny: Path) -> None:
    definition, manifest = get_suite(TINY), read_manifest(TINY, root=tiny)
    keys = {spec.task: run.data_key(spec, manifest) for spec in definition.tasks}
    assert len(set(keys.values())) == len(definition.tasks)
    packaged = read_manifest(TINY)
    assert keys == {spec.task: run.data_key(spec, packaged) for spec in definition.tasks}
    spec = definition.task("L2-O01")
    assert run.data_key(dataclasses.replace(spec, seed=1), manifest) != keys["L2-O01"]
    for name in run.INPUT_FILES:  # a file that differs in one exact column
        other = json.loads((tiny / "manifest.json").read_text(encoding="utf-8"))
        (task,) = [entry for entry in other["tasks"] if entry["task"] == "L2-O01"]
        (file,) = [entry for entry in task["files"] if entry["path"] == f"L2-O01/{name}"]
        file["columns"][0]["digest"]["sha256"] = "0" * 64
        files = {entry["path"]: entry for entry in task["files"]}
        changed = SimpleNamespace(file=files.__getitem__)
        assert run.data_key(spec, changed) != keys["L2-O01"], name


def test_other_data_are_fitted_again(
    copied: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, before = run.data_key, digests(copied)
    rebuilt = ("L0-O01", "L2-H01")
    monkeypatch.setattr(
        run,
        "data_key",
        lambda spec, manifest: real(spec, manifest) + ("x" if spec.task in rebuilt else ""),
    )
    with pytest.raises(ValueError, match="L0-O01: the files are not those of the record, or the"):
        run.finalize(copied, suite_dir=tiny)
    scored = run.read_results(run.score(copied, suite_dir=tiny)).scores["frequency"]
    assert set(scored["baseline-glm"]) == {"L2-O01", "L4T-O01"}  # nothing stale is scored
    records = run.fit(copied, suite=TINY, suite_dir=tiny, tasks=SMALL, family=FAMILY)
    assert {(record["entry"], record["task"]) for record in records} == {
        (name, task) for name in NAMES for task in rebuilt
    }
    assert digests(copied) == before
    assert len(run.finalize(copied, suite_dir=tiny)) == len(NAMES)
    run.score(copied, suite_dir=tiny)  # the same predictions, but for other data
    stored = json.loads((copied / "scores" / "L0-O01.json").read_text(encoding="utf-8"))
    assert stored["data"].endswith("x")


def test_scores_need_the_code_of_the_predictions(copied: Path, tiny: Path) -> None:
    state = json.loads((copied / "run.json").read_text(encoding="utf-8"))
    run.write_json(copied / "run.json", state | {"code": "another"})
    with pytest.raises(ValueError, match="was started with another code"):
        run.score(copied, suite_dir=tiny)


def test_unknown_rows(made: SimpleNamespace, tiny: Path) -> None:
    for command in (
        functools.partial(run.fit, made.out, suite=TINY, family=FAMILY),
        functools.partial(run.finalize, made.out),
    ):
        with pytest.raises(ValueError, match="unknown row 'baseline-gml'; the rows are baseline-"):
            command(suite_dir=tiny, names=["baseline-glm", "baseline-gml"])


@pytest.mark.parametrize("key", ["code", "versions", "platform", "recipe"])
def test_a_directory_holds_one_kind_of_run(copied: Path, tiny: Path, key: str) -> None:
    state = json.loads((copied / "run.json").read_text(encoding="utf-8"))
    state[key] = "another"
    run.write_json(copied / "run.json", state)
    with pytest.raises(ValueError, match=f"was started with another {key}; use a new directory"):
        run.fit(copied, suite=TINY, suite_dir=tiny, family=FAMILY)


def test_other_family_worlds_need_another_directory(copied: Path, tiny: Path) -> None:
    with pytest.raises(ValueError, match="was started with another family"):
        run.fit(copied, suite=TINY, suite_dir=tiny, family=run.Family((1,), (3, 4)))


# --- the worlds of the family -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "message"),
    [
        (run.Family(prior_worlds=(99, 100)), "tuning worlds 0-99 only"),
        (run.Family(dictionary_worlds=(150,)), "tuning worlds 0-99 only"),
        (run.Family(prior_worlds=(1000,)), "pre-registered acceptance worlds"),
        (run.Family(dictionary_worlds=(4000,)), "reserved worlds of v1.0"),
        (run.Family(prior_worlds=(10_000,)), "reserved worlds of v1.0"),
    ],
)
def test_only_tuning_worlds(
    tmp_path: Path, family: Any, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "build_world", None)
    with pytest.raises(ValueError, match=message):
        run.fit(tmp_path / "out", suite=TINY, family=family)
    assert not (tmp_path / "out").exists()


def test_the_cache_refuses_other_worlds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "build_world", None)
    for world in (100, 2003, 5000):
        with pytest.raises(ValueError, match=f"^{world}: "):
            run.WorldCache(tmp_path)(resolve_knobs(0), world)


def test_worlds_are_built_once(
    made: SimpleNamespace, copied: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = sorted((made.out / "cache" / "worlds").glob("*/*.json"))
    assert [path.name for path in files] == ["1.json"] * 3  # levels 0, 2 and 4, whatever the task
    (copied / "records" / "family-prior" / "L2-H01.json").unlink()
    monkeypatch.setattr(run, "build_world", None)
    records = run.fit(copied, suite=TINY, suite_dir=tiny, tasks=SMALL, family=FAMILY)
    assert [record["task"] for record in records] == ["L2-H01"]
    assert digests(copied) == digests(made.out)


def test_a_world_that_cannot_be_built_is_remembered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def refuse(knobs: object, dgp_seed: int) -> None:
        calls.append(dgp_seed)
        raise WorldError("no candidate")

    monkeypatch.setattr(run, "build_world", refuse)
    store = run.WorldCache(tmp_path)
    for _ in range(2):
        with pytest.raises(WorldError, match="no candidate"):
            store(resolve_knobs(2), 7)
    assert calls == [7]
    assert run.build_job(run.WorldJob(2, 7, (), tmp_path)) is False


def test_a_damaged_world_file_is_built_again(tmp_path: Path) -> None:
    store, knobs = run.WorldCache(tmp_path), resolve_knobs(0)
    world = store(knobs, 1)
    path = store.path(knobs, 1)
    good = path.read_bytes()
    path.write_bytes(good[:100])
    assert store(knobs, 1).to_dict() == world.to_dict()
    assert path.read_bytes() == good


# --- refused fits -----------------------------------------------------------------------------


def test_a_refused_fit_is_an_error_and_the_other_rows_are_kept(tiny: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    names = ("baseline-null", "baseline-gam", "baseline-lightgbm")
    with pytest.raises(RuntimeError, match=r"baseline-gam, frequency: ValueError: PoissonGAM\.fit"):
        run.fit(out, suite=TINY, suite_dir=tiny, tasks=["L3-O01"], names=names, family=FAMILY)
    assert {path.parent.name for path in (out / "records").glob("*/*.json")} == {
        "baseline-null",
        "baseline-lightgbm",
    }


def test_a_refused_fit_can_become_the_constant(made: SimpleNamespace) -> None:
    refused = {
        (record["entry"], file)
        for record in made.first + made.late
        for file, how in record["files"].items()
        if how["refused"]
    }
    assert refused == {("baseline-gam", f"{task}.frequency.npy") for task in LATE}
    assert np.array_equal(
        values(made.out, "baseline-gam", "L4T-H01", "frequency"),
        values(made.out, "baseline-null", "L4T-H01", "frequency"),
    )
    document = json.loads(
        (made.out / "submissions" / "baseline-gam" / "submission.json").read_text(encoding="utf-8")
    )
    assert document["description"].endswith(
        "The constant of Null where the fit was refused: L4T-H01.frequency, L4T-O01.frequency."
    )
    text = run.page(run.read_results(made.scores))
    assert "## Refused fits" in text
    assert "- `baseline-gam`, L4T-O01, frequency: ValueError: PoissonGAM.fit" in text


def test_any_failure_of_a_row_leaves_the_others(
    tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lightgbm

    def fail(context: object) -> None:
        raise lightgbm.basic.LightGBMError("inner failure")  # neither ValueError nor RuntimeError

    rows = dict(run.entries())
    rows["baseline-lightgbm"] = dataclasses.replace(
        rows["baseline-lightgbm"], models={"frequency": ("model", fail)}
    )
    monkeypatch.setattr(run, "entries", lambda: rows)
    out, names = tmp_path / "out", ("baseline-null", "baseline-lightgbm", "family-dictionary")
    with pytest.raises(RuntimeError, match="baseline-lightgbm: LightGBMError: inner failure"):
        run.fit(
            out,
            suite=TINY,
            suite_dir=tiny,
            tasks=["L0-O01"],
            names=names,
            family=FAMILY,
            null_for_refused=True,  # a fault is not a refusal of the data
        )
    assert {path.parent.name for path in (out / "records").glob("*/*.json")} == {
        "baseline-null",
        "family-dictionary",
    }


def test_troubled_fits_are_told(
    tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def poor(context: Any) -> np.ndarray:
        warnings.warn("PoissonGLM did not converge in 100 IRLS iterations; ...", stacklevel=1)
        return np.concatenate([[1e-30, 1e9], np.full(len(context.test) - 2, 0.1)])

    def refuse(context: object) -> None:
        raise ValueError("no")

    rows = dict(run.entries())
    rows["baseline-glmm"] = dataclasses.replace(
        rows["baseline-glmm"], models={"frequency": ("model", poor)}
    )
    rows["baseline-gam"] = dataclasses.replace(
        rows["baseline-gam"], models={"frequency": ("model", refuse)}
    )
    monkeypatch.setattr(run, "entries", lambda: rows)
    out = tmp_path / "out"
    names = ("baseline-null", "baseline-gam", "baseline-glmm")
    run.fit(
        out,
        suite=TINY,
        suite_dir=tiny,
        tasks=["L0-O01"],
        names=names,
        family=FAMILY,
        null_for_refused=True,
    )
    notes = capsys.readouterr().err.splitlines()
    trouble = "did not converge; 2 predictions clipped to the range of the format"
    assert notes == [
        "note: baseline-gam, L0-O01.frequency.npy: refused, the constant of Null instead: "
        "ValueError: no",
        f"note: baseline-glmm, L0-O01.frequency.npy: {trouble}",
    ]
    results = run.read_results(run.score(out, suite_dir=tiny))
    assert results.refused == (("baseline-gam", "L0-O01", "frequency", "ValueError: no"),)
    assert results.doubtful == (("baseline-glmm", "L0-O01", "frequency", trouble),)
    assert f"- `baseline-glmm`, L0-O01, frequency: {trouble}" in run.page(results)


@pytest.mark.parametrize("module", ["_regression", "_sparse", "gamma", "glmm"])
def test_the_words_of_a_fit_that_did_not_converge(module: str) -> None:
    # Every engine that can stop early warns in the words that the runner looks for.
    source = (ROOT / "insbench" / "baselines" / f"{module}.py").read_text(encoding="utf-8")
    assert f"{{model}} {run.NOT_CONVERGED}" in source


def test_a_product_needs_both_models() -> None:
    context = SimpleNamespace(fitted={"frequency": np.ones(3)})
    with pytest.raises(ValueError, match="needs the severity model, which was refused"):
        run._product(context)


# --- submissions ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_every_row_is_a_valid_submission(made: SimpleNamespace, tiny: Path, name: str) -> None:
    manifest = read_manifest(TINY, root=tiny)
    folder = made.out / "submissions" / name
    submission = read_submission(folder, manifest, allow_reference=True)
    assert submission.metadata["track"] == "reference"
    assert submission.metadata["declarations"] == run.declarations(name)
    cells = {"L0", "L2"} if name == "baseline-glmm" else {"L0", "L2", "L4T"}
    assert {target: set(entered) for target, entered in submission.cells.items()} == dict.fromkeys(
        TARGETS_OF[name], cells
    )
    for entered in submission.cells.values():
        assert set(entered.values()) == {frozenset({"open", "hidden"})}
    # A participant cannot use the track.
    with pytest.raises(SubmissionError, match=r"E205 .*track"):
        read_submission(folder, manifest)


@pytest.mark.parametrize("name", NAMES)
def test_the_scores_are_those_of_the_leaderboard(
    made: SimpleNamespace, tiny: Path, truths: Callable[[str], Any], name: str
) -> None:
    manifest = read_manifest(TINY, root=tiny)
    folder = made.out / "submissions" / name
    submission = read_submission(folder, manifest, allow_reference=True)
    published = score_submission(submission, manifest, truths, part="open")
    results = run.read_results(made.scores)
    for target in TARGETS_OF[name]:
        assert {task: round(value, 4) for task, value in results.scores[target][name].items()} == {
            task: value
            for cell in published[target].values()
            for task, value in (cell.per_world or {}).items()
        }


def test_scores_and_ceilings_of_a_task(made: SimpleNamespace) -> None:
    results = run.read_results(made.scores)
    task = open_task("L2-O01", suite=TINY)
    _, test = task.split("random", 0.2)
    prediction = values(made.out, "baseline-glm", "L2-O01", "severity").astype(np.float64)
    expected = task.evaluate_severity(prediction, on=test).score
    assert results.scores["severity"]["baseline-glm"]["L2-O01"] == pytest.approx(
        expected, abs=1e-12
    )
    ceilings = task.ceilings(on=test)
    assert results.ceilings["L2-O01"] == {
        "linear": ceilings.linear,
        "additive": ceilings.additive,
    }


def test_nothing_is_scored_twice(
    made: SimpleNamespace, copied: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "score_job", None)
    assert run.score(copied).read_bytes() == made.scores.read_bytes()


def test_changed_predictions_are_scored_again(copied: Path) -> None:
    before = run.read_results(run.score(copied)).scores["frequency"]
    file = "L0-O01.frequency.npy"
    path = copied / "submissions" / "baseline-null" / file
    shutil.copy(copied / "submissions" / "family-prior" / file, path)
    record_path = run.record_path(copied, "baseline-null", "L0-O01")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["files"][file]["sha256"] = run.sha256_file(path)
    run.write_json(record_path, record)
    after = run.read_results(run.score(copied)).scores["frequency"]
    assert after["baseline-null"]["L0-O01"] == before["family-prior"]["L0-O01"]
    assert after["baseline-null"]["L0-O01"] != before["baseline-null"]["L0-O01"]


def test_the_tool_of_the_mark_reads_the_scores(made: SimpleNamespace) -> None:
    module = run.family_risk()
    rows = module.cell_rows(module.read_lines(made.scores))
    results = run.read_results(made.scores)
    assert set(rows) == {"L0", "L2", "L4T"}
    assert rows["L2"]["family-dictionary"] == {
        "L2-O01": results.scores["frequency"]["family-dictionary"]["L2-O01"]
    }
    assert "baseline-glmm" not in rows["L4T"]


def test_finalize_refuses(
    copied: Path, tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="holds no run"):
        run.finalize(tmp_path / "nothing", suite_dir=tiny)
    folder = copied / "submissions" / "family-prior"
    shutil.copy(folder / "L0-O01.frequency.npy", folder / "L1-O01.frequency.npy")
    json_before = (copied / "submissions" / "baseline-null" / "submission.json").stat().st_mtime_ns
    with pytest.raises(ValueError, match="family-prior: the prediction files and the records"):
        run.finalize(copied, suite_dir=tiny)
    after = (copied / "submissions" / "baseline-null" / "submission.json").stat().st_mtime_ns
    assert after == json_before  # checked before anything is written
    shutil.rmtree(copied / "records" / "family-prior")
    with pytest.raises(ValueError, match="family-prior: no predictions; run fit"):
        run.finalize(copied, suite_dir=tiny)
    (copied / "submissions" / "baseline-gam" / ".L0-O01.frequency.npy.x.tmp").write_bytes(b"x")
    assert len(run.finalize(copied, suite_dir=tiny, names=["baseline-gam"])) == 1
    monkeypatch.setattr(
        run,
        "read_manifest",
        lambda suite, root: dataclasses.replace(read_manifest(suite), status="open-only"),
    )
    with pytest.raises(ValueError, match="open-only, and a submission needs a complete hidden"):
        run.finalize(copied)


def test_finalize_names_the_cells_without_predictions(
    copied: Path, tiny: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run.finalize(copied, suite_dir=tiny, names=["baseline-glmm"])
    (note,) = capsys.readouterr().err.splitlines()
    absent = [
        f"{cell} ({part})" for cell in ("L1", "L3", "L4", "L4T") for part in ("open", "hidden")
    ]
    assert note == f"note: baseline-glmm has no predictions for {', '.join(absent)}"


def test_damaged_files_are_refused_before_a_fit(tiny: Path, tmp_path: Path, no_fit: object) -> None:
    root = Path(shutil.copytree(tiny, tmp_path / "suite"))
    path = root / "L0-H01" / "train_policies.csv.gz"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="are not those of suite-tiny: L0-H01/train_policies"):
        run.fit(tmp_path / "out", suite=TINY, suite_dir=root, tasks=["L0-H01"], family=FAMILY)


# --- the page ---------------------------------------------------------------------------------


def invented(tmp_path: Path) -> Any:
    """Results of a whole suite of 6 cells with 8 open and 12 hidden worlds, all invented."""
    levels = {"L0": 0, "L1": 1, "L2": 2, "L3": 3, "L4": 4, "L4T": 4}
    cells = [
        {
            "cell": cell,
            "level": level,
            "split": "out_of_time" if cell == "L4T" else "random",
            "overrides": {"n_interactions": 4} if level == 2 else {},
            "open": [f"{cell}-O{w:02d}" for w in range(1, 9)],
            "n_hidden": 12,
        }
        for cell, level in levels.items()
    ]
    lines: list[dict[str, Any]] = [
        {"kind": "run", "n_policies": 200_000, "cells": cells}
        | run.run_state("suite-2027.1", run.Family())
    ]
    for cell in cells:
        for w, task in enumerate(cell["open"]):
            lines.append(
                {"kind": "ceilings", "target": "ceilings", "task": task}
                | {"linear": 0.8, "additive": 0.9 + 0.001 * w}
            )
            for k, (name, entry) in enumerate(run.entries().items()):
                value = 0.5 + 0.05 * k + 0.01 * w * (k % 3)
                if name == "baseline-null":
                    value = -0.001 * w
                if name == "family-dictionary" and cell["cell"] == "L0":
                    value = 0.3
                for target in entry.models:
                    lines.append(
                        {"kind": "score", "row": name, "task": task, "target": target}
                        | {"score": value, "refused": None}
                    )
    path = tmp_path / "open_scores.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return run.read_results(path)


def table_row(text: str, heading: str, first: str) -> list[str]:
    """Return the cells of the row that starts with `first` in the table below `heading`."""
    section = re.split(r"\n#{2,3} ", text.split(f"# {heading}\n", 1)[1], maxsplit=1)[0]
    (row,) = [line for line in section.splitlines() if line.startswith(f"| {first} |")]
    return [cell.strip() for cell in row.strip("|").split("|")][1:]


def test_the_page_of_a_whole_suite(tmp_path: Path) -> None:
    results = invented(tmp_path)
    assert run.missing_scores(results) == []
    text = run.page(results)
    assert text == run.page(run.read_results(tmp_path / "open_scores.jsonl"))
    glm = [0.55 + 0.01 * w for w in range(8)]
    gam = [0.60 + 0.02 * w for w in range(8)]
    row = table_row(text, "Frequency", "`baseline-glm`")
    assert row == [f"{statistics.fmean(glm):.4f} ± {statistics.stdev(glm):.4f}"] * 6
    # Below 0 a Score counts as 0; 7 of the 8 invented ones are negative.
    assert table_row(text, "Frequency", "`baseline-null`") == ["0.0000 ± 0.0000 (7*)"] * 6
    assert table_row(text, "Frequency", "*linear ceiling*") == ["0.8000 ± 0.0000"] * 6
    pair = f"`baseline-glm` {MINUS} `baseline-gam`"
    difference = [a - b for a, b in zip(glm, gam, strict=True)]
    mean, sd = statistics.fmean(difference), statistics.stdev(difference)
    expected = f"{MINUS}{-mean:.4f} ± {sd:.4f}"
    assert table_row(text, "Paired differences, frequency", pair) == [expected] * 6
    half = 2.200985 * sd / math.sqrt(12)  # t(0.975, 11) of spec §14.4
    assert table_row(text, "Resolution, frequency", pair) == [f"{half:.4f}"] * 6
    # 21 pairs of 7 rows for the frequency, 1 and 3 for the other targets, each in two tables.
    assert text.count(f"` {MINUS} `") == 2 * (21 + 1 + 3)
    assert "| L2 | 2 | random | n_interactions=4 | 8 | 12 |" in text
    assert "| L4T | 4 | out of time | none | 8 | 12 |" in text
    assert "Fits to read with care" not in text
    assert "Refused fits" not in text
    assert "NaN" not in text
    assert "nan" not in text


def test_the_criterion_w4(tmp_path: Path) -> None:
    text = run.page(invented(tmp_path))
    heading = "What reading the generator buys (W4)"
    # The dictionary has 0.3 at L0, and 0.8 elsewhere; the GLMM (0.7 + 0.01 w) counts at L3 and L4.
    lightgbm, glmm = 0.65, 0.70 + 0.035
    gam = 0.60 + 0.07
    best = max(lightgbm, gam)
    assert table_row(text, heading, "L0") == [
        "0.3000",
        f"{best:.4f}",
        f"{MINUS}{best - 0.3:.4f}",
        "holds",
    ]
    dictionary = 0.80
    assert table_row(text, heading, "L2") == [
        f"{dictionary:.4f}",
        f"{best:.4f}",
        f"+{dictionary - best:.4f}",
        "fails",
    ]
    assert table_row(text, heading, "L4T")[1] == f"{glmm:.4f}"


def test_an_incomplete_page(made: SimpleNamespace) -> None:
    results = run.read_results(made.scores)
    missing = run.missing_scores(results)
    assert "ceilings L1-O01" in missing
    assert "baseline-glmm L4T-O01 frequency" in missing
    assert "baseline-glm L2-O01 severity" not in missing
    text = run.page(results)
    assert table_row(text, "Frequency", "`baseline-glmm`")[1] == "—"
    heading = "What reading the generator buys (W4)"
    assert {table_row(text, heading, cell)[-1] for cell in ("L0", "L1", "L4T")} == {"not judged"}
    assert "Resolution" not in text  # one world per cell has no spread


def test_not_a_file_of_the_runner(tmp_path: Path) -> None:
    path = tmp_path / "other.jsonl"
    path.write_text('{"kind": "world"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="is not a file of the command score"):
        run.read_results(path)


# --- the command line -------------------------------------------------------------------------


def test_commands(
    copied: Path, tiny: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["fit", str(copied), "--suite", TINY, "--suite-dir", str(tiny), "--tasks", *SMALL]
    assert run.main(command, family=FAMILY) == 0
    assert "| L2 | family-dictionary | 2 |" in capsys.readouterr().out
    code = "https://example.org/insbench/leaderboard/baselines"
    command = ["finalize", str(copied), "--suite-dir", str(tiny), "--code-url", code]
    assert run.main(command) == 0
    assert capsys.readouterr().out.count("submission.json") == len(NAMES)
    document = json.loads(
        (copied / "submissions" / "family-prior" / "submission.json").read_text(encoding="utf-8")
    )
    assert document["code_url"] == code
    assert run.main(["score", str(copied)]) == 0
    page = tmp_path / "page.md"
    capsys.readouterr()
    assert run.main(["table", str(copied), "--page", str(page)]) == 2
    assert "results are missing: ceilings L1-O01" in capsys.readouterr().err
    assert not page.exists()
    assert run.main(["table", str(copied), "--page", str(page), "--partial"]) == 0
    first = page.read_bytes()
    assert run.main(["table", str(copied), "--page", str(page), "--partial"]) == 0
    assert page.read_bytes() == first


def test_exit_statuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = str(tmp_path / "out")
    assert run.main(["fit", out, "--suite", "suite-x"]) == 2
    assert "unknown suite" in capsys.readouterr().err
    assert run.main(["score", out]) == 2
    assert run.main(["table", out, "--page", str(tmp_path / "page.md")]) == 2
    with pytest.raises(SystemExit) as stop:
        run.main(["fit", out, "--workers", "0"])
    assert stop.value.code == 2

    def failing(error: BaseException) -> Callable[..., None]:
        def command(*arguments: object, **options: object) -> None:
            raise error

        return command

    monkeypatch.setattr(run, "fit", failing(RuntimeError("1 of 2 jobs failed")))
    assert run.main(["fit", out]) == 1
    monkeypatch.setattr(run, "fit", failing(KeyboardInterrupt()))
    assert run.main(["fit", out]) == 130


# --- a suite of full size ---------------------------------------------------------------------


@pytest.mark.slow
def test_every_row_on_the_practice_suite(tmp_path: Path) -> None:
    """Every row fits every task of 200,000 policies and gives a valid, scored submission.

    The family rows learn from two worlds here, as in the fast tests: the 100 worlds of the
    real rows take minutes to build and change no path of the runner.
    """
    definition, root, out = get_suite("suite-practice"), tmp_path / "suite", tmp_path / "out"
    build_suite(definition, root, selection="all", key=PRACTICE_KEY)
    records = run.fit(out, suite="suite-practice", suite_dir=root, family=FAMILY)
    assert len(records) == len(definition.tasks) * len(NAMES)
    for record in records:
        for file, how in record["files"].items():
            assert how["refused"] is None, (record["entry"], file)
            assert how["clipped"] == 0, (record["entry"], file)
    assert len(run.finalize(out, suite_dir=root)) == len(NAMES)
    results = run.read_results(run.score(out, suite_dir=root))
    assert run.missing_scores(results) == []
    manifest = read_manifest("suite-practice", root=root)
    for name in NAMES:
        submission = read_submission(out / "submissions" / name, manifest, allow_reference=True)
        published = score_submission(
            submission,
            manifest,
            lambda task: truth_table(definition.task(task), manifest),
            part="open",
        )
        assert {target: set(cells) for target, cells in published.items()} == {
            target: set(definition.cells) for target in TARGETS_OF[name]
        }
        for target, cells in published.items():
            for cell in cells.values():
                assert (
                    dict(cell.per_world or {}).items()
                    <= {
                        task: round(value, 4)
                        for task, value in results.scores[target][name].items()
                    }.items()
                )
    frequency = results.scores["frequency"]
    for cell in definition.cells:
        task = f"{cell}-O01"
        assert frequency["baseline-null"][task] <= 0.0
        for name in ("baseline-lightgbm", "baseline-glmm"):
            assert frequency[name][task] > 0.0
        # One coefficient per postcode costs the flat models most of their Score at levels 3 and 4
        # (below 0 is possible: the flat GAM has -0.06 to 0.23 at level 4 on tuning worlds).
        for name in ("baseline-glm", "baseline-gam"):
            if cell in ("L0", "L1", "L2"):
                assert frequency[name][task] > 0.0
            else:
                assert frequency[name][task] < frequency["baseline-glmm"][task]
    # At levels 0 to 2 the GLMM has no random effect and is the GLM (spec §12.10).
    for task in ("L0-O01", "L1-O01", "L2-O01"):
        assert frequency["baseline-glmm"][task] == pytest.approx(
            frequency["baseline-glm"][task], abs=1e-6
        )
    assert "| L4T | " in run.page(results)
