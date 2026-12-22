"""Suite definitions (spec §14.4; package SUITE-A).

Every definition of the package data loads and validates, every validation rule has a failing
example, the practice suites hold the seeds and commitments of the spec, and ``open_task`` is
``make_task`` with the recorded arguments. The test of ``suite-2027.1`` is package DATA's
(``tests/suite/test_suite_2027_1.py``).
"""

import copy
import dataclasses
import json
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from insbench import make_task
from insbench.config import KNOB_NAMES
from insbench.suite import SuiteDefinition, TaskSpec, get_suite, list_suites, open_task
from insbench.suite._definition import (
    DEFINITION_SCHEMA,
    OPEN_SEED_BLOCKS,
    definition_text,
    load_definition,
    parse_definition,
)
from insbench.suite._keys import PRACTICE_KEY, descriptor_sha256, key_commitment
from insbench.suite._manifest import SuiteMismatch

DATA = Path(__file__).resolve().parents[2] / "insbench" / "suite" / "data"
PRACTICE = {"suite-practice": (200_000, 27_900_000), "suite-tiny": (2_000, 27_950_000)}
CELLS = (
    ("L0", 0, "random"),
    ("L1", 1, "random"),
    ("L2", 2, "random"),
    ("L3", 3, "random"),
    ("L4", 4, "random"),
    ("L4T", 4, "out_of_time"),
)
COMMITMENTS = {
    "suite-practice": "28edc3e966301270f64d663c6cb1890bbdf5977fc72462ee3725b5d90133e154",
    "suite-tiny": "655d74962af6584f160e87ea3ec08dcb1b685a2862253d94caa3bac3dda5c0ef",
}


def tiny_document() -> dict[str, Any]:
    return json.loads((DATA / "suite-tiny" / "definition.json").read_text(encoding="utf-8"))


def test_list_suites() -> None:
    names = list_suites()
    assert names == tuple(sorted(names))
    assert {"suite-practice", "suite-tiny"} <= set(names)
    # package DATA adds suite-2027.1; then the list is exactly the three names
    assert set(names) <= {"suite-2027.1", "suite-practice", "suite-tiny"}


@pytest.mark.parametrize("name", list_suites())
def test_every_packaged_definition_loads_and_is_written_canonically(name: str) -> None:
    definition = get_suite(name)
    path = DATA / name / "definition.json"
    assert load_definition(path) == definition
    text = path.read_text(encoding="utf-8")
    assert text == definition_text(json.loads(text))  # indent 1, sorted keys, ASCII, LF


@pytest.mark.parametrize("name", list(PRACTICE))
def test_practice_suites(name: str) -> None:
    n_policies, base = PRACTICE[name]
    definition = get_suite(name)
    assert definition.practice is True
    assert definition.n_policies == n_policies
    assert definition.test_size == "0.2"
    assert definition.targets == ("frequency", "severity", "pure_premium")
    assert definition.knob_names == KNOB_NAMES
    assert len(definition.knob_names) == 29
    assert definition.build == 1
    assert definition.generator == "1.0.0"
    assert definition.key_commitment == COMMITMENTS[name]
    assert definition.key_commitment == key_commitment(PRACTICE_KEY, name)
    assert definition.cells == tuple(cell for cell, _, _ in CELLS)
    assert len(definition.tasks) == 12
    expected = []
    for index, (cell, level, split) in enumerate(CELLS):
        expected += [f"{cell}-O01", f"{cell}-H01"]
        open_spec = definition.task(f"{cell}-O01")
        hidden_spec = definition.task(f"{cell}-H01")
        assert open_spec.dgp_seed == base + 1000 * index + 1
        assert open_spec.seed == base + 1000 * index + 501
        assert open_spec.descriptor_sha256 is None
        assert open_spec.sample_streams == "plain"
        assert hidden_spec.dgp_seed is None
        assert hidden_spec.seed is None
        assert hidden_spec.sample_streams == "hmac-sha256-v1"
        assert hidden_spec.descriptor_sha256 == descriptor_sha256(hidden_spec.descriptor())
        for spec in (open_spec, hidden_spec):
            assert (spec.level, spec.split_kind, dict(spec.overrides)) == (level, split, {})
            assert spec.n_policies == n_policies
    assert [spec.task for spec in definition.tasks] == expected
    low, high = OPEN_SEED_BLOCKS[name]
    seeds = [
        value
        for spec in definition.select(visibility="open")
        for value in (spec.dgp_seed, spec.seed)
    ]
    assert all(value is not None and low <= value <= high for value in seeds)
    assert len(set(seeds)) == len(seeds)


def test_open_seed_blocks() -> None:
    assert dict(OPEN_SEED_BLOCKS) == {
        "suite-2027.1": (27_100_000, 27_199_999),
        "suite-practice": (27_900_000, 27_949_999),
        "suite-tiny": (27_950_000, 27_999_999),
    }


def test_task_spec_and_select() -> None:
    tiny = get_suite("suite-tiny")
    spec = tiny.task("L4T-H01")
    assert (spec.suite, spec.cell, spec.world, spec.visibility) == (
        "suite-tiny",
        "L4T",
        "H01",
        "hidden",
    )
    with pytest.raises(TypeError):
        spec.overrides["frailty_var"] = 0.1  # type: ignore[index]
    knobs = spec.knobs()
    assert tuple(knobs) == KNOB_NAMES
    assert knobs["missing_rate"] == 0.1
    assert [s.task for s in tiny.select(cell="L2")] == ["L2-O01", "L2-H01"]
    assert len(tiny.select(visibility="hidden")) == 6
    assert tiny.select(cell="L2", visibility="open") == (tiny.task("L2-O01"),)
    assert tiny.select() == tiny.tasks
    with pytest.raises(ValueError, match="visibility"):
        tiny.select(visibility="secret")
    with pytest.raises(ValueError, match="unknown task") as caught:
        tiny.task("L2-H13")
    assert str(caught.value) == "unknown task 'L2-H13' in suite-tiny"
    with pytest.raises(SuiteMismatch) as mismatch:
        dataclasses.replace(spec, knob_names=("no_such_knob",)).knobs()
    assert str(mismatch.value) == "L4T-H01: descriptor"
    assert isinstance(tiny, SuiteDefinition)
    assert isinstance(spec, TaskSpec)


def test_definitions_hash_pickle_and_copy() -> None:
    tiny = get_suite("suite-tiny")
    again = pickle.loads(pickle.dumps(tiny))  # for a process pool over the tasks of a suite
    assert again == tiny == copy.deepcopy(tiny)
    assert hash(again) == hash(tiny)
    assert len({*tiny.tasks, *again.tasks}) == len(tiny.tasks)
    spec = pickle.loads(
        pickle.dumps(dataclasses.replace(tiny.tasks[0], overrides={"frailty_var": 0.1}))
    )
    assert spec != tiny.tasks[0]
    assert dict(spec.overrides) == {"frailty_var": 0.1}
    with pytest.raises(TypeError):
        spec.overrides["frailty_var"] = 0.2


def test_get_suite_names_the_closest_suite() -> None:
    names = ", ".join(repr(name) for name in list_suites())
    with pytest.raises(ValueError, match="unknown suite") as caught:
        get_suite("suite-tinny")
    assert str(caught.value) == (
        f"unknown suite 'suite-tinny'; available: {names} (did you mean 'suite-tiny'?)"
    )


@pytest.mark.parametrize(
    "label",
    ["L0-O01", "L4T-O01"]
    + [spec.task for spec in get_suite("suite-tiny").select(visibility="hidden")],
)
def test_open_task_equals_make_task(label: str) -> None:
    # the other open tasks are compared with their published files in test_files.py
    spec = get_suite("suite-tiny").task(label)
    if spec.visibility == "hidden":
        with pytest.raises(ValueError, match="is hidden") as caught:
            open_task(label, suite="suite-tiny")
        assert str(caught.value) == f"task {label} is hidden: its seeds are not published"
        return
    task = open_task(label, suite="suite-tiny")
    assert spec.dgp_seed is not None
    assert spec.seed is not None
    direct = make_task(
        spec.level,
        n_policies=spec.n_policies,
        dgp_seed=spec.dgp_seed,
        seed=spec.seed,
        overrides=dict(spec.overrides),
    )
    assert task.data == direct.data
    assert type(task.seed) is int


# --- validation: one failing example per rule ----------------------------------------------------


def _set(path: tuple[Any, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        target = document
        for step in path[:-1]:
            target = target[step]
        target[path[-1]] = value

    return change


def _delete(key: str) -> Callable[[dict[str, Any]], None]:
    return lambda document: document.pop(key)


def _override_an_unrecorded_knob(document: dict[str, Any]) -> None:
    document["knob_names"].remove("exposure_error_rate")
    document["cells"][0]["overrides"] = {"exposure_error_rate": 0.1}


def _swap_tasks(document: dict[str, Any]) -> None:
    tasks = document["tasks"]
    tasks[0], tasks[1] = tasks[1], tasks[0]


def _duplicate_seed(document: dict[str, Any]) -> None:
    document["tasks"][2]["seed"] = document["tasks"][0]["dgp_seed"]


def _hidden_with_seed(document: dict[str, Any]) -> None:
    document["tasks"][1]["seed"] = 27_950_999


def _open_with_descriptor(document: dict[str, Any]) -> None:
    document["tasks"][0]["descriptor_sha256"] = "0" * 64


def _extra_task(document: dict[str, Any]) -> None:
    extra = copy.deepcopy(document["tasks"][1])
    extra.update(task="L0-H02", world="H02")
    document["tasks"].insert(2, extra)


def _duplicate_label(document: dict[str, Any]) -> None:
    document["tasks"][1]["task"] = "L0-O01"


def _duplicate_cell(document: dict[str, Any]) -> None:
    document["cells"][1]["cell"] = "L0"


RULES: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "schema": (_set(("schema",), "insbench.suite.definition/2"), "the schema must be"),
    "missing key": (_delete("targets"), "top-level keys differ"),
    "unknown key": (_set(("base_url",), None), "top-level keys differ"),
    "suite name": (_set(("suite",), "Suite-Tiny"), "the suite name must match"),
    "directory": (_set(("suite",), "suite-practice"), "differs from its directory"),
    "practice flag": (_set(("practice",), False), "practice must be true exactly when"),
    "commitment": (_set(("key_commitment",), "a" * 64), "practice must be true exactly when"),
    "commitment form": (_set(("key_commitment",), "A" * 64), "key_commitment must be"),
    "n_policies": (_set(("n_policies",), 1), "n_policies must be"),
    "test_size": (_set(("test_size",), 0.2), "test_size must be"),
    "targets": (_set(("targets",), ["frequency"]), "targets must be"),
    "knob_names repeat": (
        _set(("knob_names",), ["target_freq", "target_freq"]),
        "knob_names repeats",
    ),
    "build": (_set(("build",), 0), "build must be"),
    "generator": (_set(("generator",), ""), "generator must be"),
    "sample_streams": (_set(("sample_streams", "hidden"), "plain"), "sample_streams must be"),
    "cell label": (_set(("cells", 0, "cell"), "l0"), "the label must match"),
    "cell repeated": (_duplicate_cell, "occurs twice"),
    "cell index": (_set(("cells", 1, "index"), 7), "index must equal its position"),
    "cell split": (_set(("cells", 0, "split"), "temporal"), "split must be"),
    "override outside knob_names": (
        _override_an_unrecorded_knob,
        "overrides outside knob_names",
    ),
    "n_open": (_set(("cells", 0, "n_open"), 2), "exactly n_open open tasks"),
    "task order": (_swap_tasks, "exactly n_open open tasks"),
    "extra task": (_extra_task, "exactly n_open open tasks"),
    "label repeated": (_duplicate_label, "occurs twice"),
    "label form": (_set(("tasks", 0, "task"), "L0-O1"), "the label must be <cell>-<world>"),
    "hidden with a seed": (_hidden_with_seed, "an open task has both seeds"),
    "open with a descriptor": (_open_with_descriptor, "an open task has both seeds"),
    "seed type": (_set(("tasks", 0, "seed"), "27950501"), "must be an integer in [0, 2^53)"),
    "seed outside the block": (_set(("tasks", 0, "seed"), 27_900_501), "outside the suite's"),
    "seed twice": (_duplicate_seed, "a seed value occurs twice"),
    "descriptor form": (
        _set(("tasks", 1, "descriptor_sha256"), "xyz"),
        "descriptor_sha256 must be 64",
    ),
    "visibility": (_set(("tasks", 0, "visibility"), "public"), "visibility must be"),
}


@pytest.mark.parametrize("rule", list(RULES))
def test_each_validation_rule_has_a_failing_example(rule: str) -> None:
    document = tiny_document()
    parse_definition(document, "suite-tiny")  # valid before the change
    change, text = RULES[rule]
    change(document)
    with pytest.raises(ValueError, match=r"^definition of ") as caught:
        parse_definition(document, "suite-tiny")
    message = str(caught.value)
    assert message.startswith("definition of ")
    assert text in message


def test_a_suite_without_a_seed_block_has_no_open_task() -> None:
    document = tiny_document()
    document["suite"] = "suite-other"
    document["key_commitment"] = key_commitment(PRACTICE_KEY, "suite-other")
    with pytest.raises(ValueError, match="outside the suite's block"):
        parse_definition(document, "suite-other")


def test_validation_messages_hold_no_hidden_value() -> None:
    document = tiny_document()
    secret = "f" * 63 + "g"
    document["tasks"][1]["descriptor_sha256"] = secret
    with pytest.raises(ValueError, match="descriptor_sha256") as caught:
        parse_definition(document, "suite-tiny")
    assert secret not in str(caught.value)


def test_load_definition_checks_the_directory(tmp_path: Path) -> None:
    folder = tmp_path / "suite-elsewhere"
    folder.mkdir()
    path = folder / "definition.json"
    path.write_text(definition_text(tiny_document()), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from its directory 'suite-elsewhere'"):
        load_definition(path)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_definition(path)
    assert DEFINITION_SCHEMA == "insbench.suite.definition/1"
