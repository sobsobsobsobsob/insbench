"""The snapshot of the public interface and its compatibility rule (spec §14.10.5, D-175, D-176).

`build_snapshot` introspects the public surface: the export lists of ``insbench``,
``insbench.baselines`` and (provisional) ``insbench.suite``, the signatures of every public
function and method with the source text of their annotations, the public classes, the card
and the command line. ``tests/api/public_api.json`` holds the snapshot of this tree;
``tests/api/public_api_1.0.0.json`` (written by the release pull request) that of 1.0.0, against
which `compatibility_problems` checks every later 1.x tree.

Rewrite the snapshot after an intended change of the interface with::

    python -m tests.test_public_api --write

A diff of the file needs a CHANGELOG entry (CONTRIBUTING).
"""

import argparse
import ast
import copy
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

import insbench
import insbench.card
import insbench.cli
import insbench.config

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "tests" / "api" / "public_api.json"
RELEASED = ROOT / "tests" / "api" / "public_api_1.0.0.json"
FORMAT = 1

# The public modules (spec §14.10): the two stable export lists and the provisional namespace.
PUBLIC_MODULES = ("insbench", "insbench.baselines", "insbench.suite")
PROVISIONAL_MODULES = frozenset({"insbench.suite"})
# The provisional commands of the command line (spec §14.10.4); the others are stable.
PROVISIONAL_COMMANDS = frozenset({"suite"})
# Classes whose objects insbench builds: "constructor not covered" (spec §14.10.3).
CONSTRUCTOR_NOT_COVERED = frozenset(
    {
        "insbench.Calibration",
        "insbench.Card",
        "insbench.Ceilings",
        "insbench.Report",
        "insbench.Task",
        "insbench.baselines.CoefficientRecovery",
    }
)
# Public members that exist but are "not covered" (spec §14.10.3); left out of the snapshot.
MEMBERS_NOT_COVERED = frozenset(
    {
        "insbench.baselines.LightGBMPoisson.booster",
        "insbench.baselines.LightGBMTweedie.booster",
        "insbench.baselines.PoissonGLMM.n_outer",
        "insbench.baselines.PoissonGLMM.spatial",
    }
)
# Dataclass fields whose class attribute is the public path to their default (spec §14.10.3).
FIELD_CLASS_ATTRIBUTES = frozenset(
    {"insbench.Card.data_license", "insbench.Card.disclaimer", "insbench.Card.schema_version"}
)
# Annotation changes after 1.0.0, each with the changelog line that announces it:
# (public path, parameter, field or property name, or "return") -> changelog line.
ALLOWED_ANNOTATION_CHANGES: dict[tuple[str, str], str] = {}

# The kinds of parameters that accept every call of the kind before them.
WIDENINGS = frozenset(
    {
        ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD"),
        ("KEYWORD_ONLY", "POSITIONAL_OR_KEYWORD"),
    }
)
POSITIONAL = frozenset({"POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD"})
VARIADIC = frozenset({"VAR_POSITIONAL", "VAR_KEYWORD"})

Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


# --- introspection ------------------------------------------------------------------------------


@functools.cache
def _tree(path: str) -> ast.Module:
    return ast.parse(Path(path).read_text(encoding="utf-8"), filename=path)


def _definition(obj: Any) -> Definition | None:
    """Return the ``def`` or ``class`` node of a function or class, by its qualified name."""
    obj = inspect.unwrap(obj)
    qualname = getattr(obj, "__qualname__", None)
    try:
        path = inspect.getsourcefile(obj)
    except TypeError:  # a builtin
        return None
    if qualname is None or path is None or "<locals>" in qualname:
        return None
    node: Any = _tree(path)
    for part in qualname.split("."):
        found = None
        for child in node.body:
            if isinstance(child, Definition) and child.name == part:
                found = child
                break  # the first definition of a name: the getter of a property
        if found is None:
            return None
        node = found
    return node  # type: ignore[no-any-return]


def _source(node: ast.expr | None) -> str | None:
    return None if node is None else ast.unparse(node)


def _default(value: Any) -> str | None:
    if value is inspect.Parameter.empty:
        return None
    text = repr(value)
    # An object without its own repr would carry its memory address.
    return f"<{type(value).__name__}>" if re.search(r" at 0x[0-9a-fA-F]+", text) else text


def _field_annotations(cls: type) -> dict[str, str | None]:
    """Return the annotation source of every dataclass field, from the class that declares it."""
    annotations: dict[str, str | None] = {}
    for klass in reversed(cls.__mro__):
        node = _definition(klass) if klass.__module__.startswith("insbench") else None
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                annotations[statement.target.id] = _source(statement.annotation)
    return annotations


def _def_annotations(function: Any) -> tuple[dict[str, str | None], str | None]:
    """Return the annotation source of every parameter of a ``def``, and of its return."""
    node = _definition(function)
    if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        return {}, None  # no source: a builtin such as object.__init__
    arguments = node.args
    every = [
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        *([arguments.vararg] if arguments.vararg else []),
        *([arguments.kwarg] if arguments.kwarg else []),
    ]
    return {argument.arg: _source(argument.annotation) for argument in every}, _source(node.returns)


def _callable(
    function: Callable[..., Any], *, annotations: Mapping[str, str | None] | None = None
) -> dict[str, Any]:
    """Return the snapshot entry of a function, a method or a constructor (a class).

    For a class, `annotations` by parameter name (those of the dataclass fields or of the
    ``__init__``) and the return ``None``.
    """
    signature = inspect.signature(function)
    returns: str | None = None
    if annotations is None:
        annotations, returns = _def_annotations(function)
    parameters = [
        [
            parameter.name,
            parameter.kind.name,
            _default(parameter.default),
            annotations.get(parameter.name),
        ]
        for index, parameter in enumerate(signature.parameters.values())
        if not (index == 0 and parameter.name in {"self", "cls"})
    ]
    return {"parameters": parameters, "return": returns}


def _kind(attribute: Any) -> str:
    if isinstance(attribute, property | functools.cached_property):
        return "property"
    if isinstance(attribute, classmethod):
        return "classmethod"
    if isinstance(attribute, staticmethod):
        return "staticmethod"
    if inspect.isfunction(attribute):
        return "method"
    return "class attribute"


def _is_protocol(cls: type) -> bool:
    return bool(getattr(cls, "_is_protocol", False))


def _class(path: str, cls: type, callables: dict[str, Any]) -> dict[str, Any]:
    """Return the snapshot entry of a class; add its constructor and methods to `callables`."""
    fields = dataclasses.fields(cls) if dataclasses.is_dataclass(cls) else ()
    field_names = {field.name for field in fields}
    annotations = _field_annotations(cls) if fields else {}
    members: dict[str, str] = {}
    properties: dict[str, str | None] = {}
    for klass in reversed(cls.__mro__):  # the most derived definition wins
        if not klass.__module__.startswith("insbench"):
            continue
        for name in vars(klass):
            public = f"{path}.{name}"
            if public in FIELD_CLASS_ATTRIBUTES:
                members[name] = "class attribute"
            elif not (name.startswith("_") or name in field_names or public in MEMBERS_NOT_COVERED):
                members[name] = _kind(inspect.getattr_static(cls, name))
    for name, kind in members.items():
        attribute = inspect.getattr_static(cls, name)
        if kind in {"method", "classmethod", "staticmethod"}:
            callables[f"{path}.{name}"] = _callable(getattr(cls, name))
        elif kind == "property":
            getter = attribute.fget if isinstance(attribute, property) else attribute.func
            node = _definition(getter)
            returns = node.returns if isinstance(node, ast.FunctionDef) else None
            properties[name] = _source(returns)
    constructor_covered = not (
        path in CONSTRUCTOR_NOT_COVERED or _is_protocol(cls) or issubclass(cls, BaseException)
    )
    if constructor_covered:
        own = annotations if fields else _def_annotations(cls.__init__)[0]
        callables[path] = _callable(cls, annotations=own)
    equality = any(
        "__eq__" in vars(klass) for klass in cls.__mro__ if klass.__module__.startswith("insbench")
    )
    return {
        "bases": [base.__name__ for base in cls.__bases__],
        "equality": "value" if equality else "identity",
        "hashable": cls.__hash__ is not None,
        "fields": [[field.name, annotations.get(field.name)] for field in fields],
        "members": members,
        "properties": properties,
    }


def _options(parser: argparse.ArgumentParser) -> list[str]:
    return sorted(
        option
        for action in parser._actions
        if not isinstance(action, argparse._HelpAction | argparse._SubParsersAction)
        for option in action.option_strings
    )


def _commands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _cli() -> dict[str, Any]:
    parser = insbench.cli._build_parser()
    stable: dict[str, list[str]] = {}
    provisional: dict[str, Any] = {}
    for name, command in _commands(parser).items():
        if name in PROVISIONAL_COMMANDS:
            inner = _commands(command)
            provisional[name] = (
                {sub: _options(p) for sub, p in inner.items()} if inner else _options(command)
            )
        else:
            stable[name] = _options(command)
    exit_codes = sorted(
        {
            value
            for name, value in vars(insbench.cli).items()
            if name.startswith("EXIT_") and type(value) is int
        }
    )
    return {
        "program": _options(parser),
        "stable": stable,
        "provisional": provisional,
        "exit_codes": exit_codes,
    }


def _card() -> dict[str, Any]:
    card = insbench.make_task(0, n_policies=100, dgp_seed=0, seed=0).card()
    return {
        "schema_version": insbench.card.SCHEMA_VERSION,
        "min_readable_schema": insbench.card.MIN_READABLE_SCHEMA,
        "keys": list(card.to_dict()),
        "knobs": list(insbench.config.KNOB_NAMES),
    }


def build_snapshot() -> dict[str, Any]:
    """Return the snapshot of the public interface of this tree, as JSON-ready values."""
    names: dict[str, list[str]] = {}
    callables: dict[str, Any] = {}
    classes: dict[str, Any] = {}
    for module_name in PUBLIC_MODULES:
        if importlib.util.find_spec(module_name) is None:  # insbench.suite, until it exists
            continue
        module = importlib.import_module(module_name)
        names[module_name] = list(module.__all__)
        for name in module.__all__:
            obj = getattr(module, name)
            path = f"{module_name}.{name}"
            if inspect.isclass(obj):
                classes[path] = _class(path, obj, callables)
            elif callable(obj):
                callables[path] = _callable(obj)
    snapshot = {
        "format": FORMAT,
        "names": names,
        "callables": callables,
        "classes": classes,
        "card": _card(),
        "cli": _cli(),
    }
    return json.loads(json.dumps(snapshot))  # tuples as lists, as read from the file


def render(snapshot: Mapping[str, Any]) -> str:
    """Return the text of a snapshot file."""
    return json.dumps(snapshot, indent=1, sort_keys=True) + "\n"


# --- the compatibility rule ---------------------------------------------------------------------


def _provisional(path: str) -> bool:
    return any(path == module or path.startswith(f"{module}.") for module in PROVISIONAL_MODULES)


def _parameter_problems(
    path: str,
    old: Mapping[str, Any],
    new: Mapping[str, Any],
    allowed: Mapping[tuple[str, str], str],
) -> list[str]:
    problems: list[str] = []
    old_parameters = {p[0]: p for p in old["parameters"]}
    new_parameters = {p[0]: p for p in new["parameters"]}
    for name, (_, kind, default, annotation) in old_parameters.items():
        if name not in new_parameters:
            problems.append(f"parameter removed: {path}({name})")
            continue
        _, new_kind, new_default, new_annotation = new_parameters[name]
        if new_kind != kind and (kind, new_kind) not in WIDENINGS:
            problems.append(f"kind narrowed: {path}({name}): {kind} -> {new_kind}")
        # A parameter without a default may gain one; a default never changes.
        if default is not None and new_default != default:
            problems.append(f"default changed: {path}({name}): {default} -> {new_default}")
        if new_annotation != annotation and (path, name) not in allowed:
            problems.append(f"annotation changed: {path}({name}): {annotation} -> {new_annotation}")
    old_positional = [p[0] for p in old["parameters"] if p[1] in POSITIONAL]
    new_positional = [p[0] for p in new["parameters"] if p[1] in POSITIONAL]
    if new_positional[: len(old_positional)] != old_positional:
        problems.append(f"positional order changed: {path}: {old_positional} -> {new_positional}")
    for name, (_, kind, default, _) in new_parameters.items():
        if name not in old_parameters and default is None and kind not in VARIADIC:
            problems.append(f"new parameter without default: {path}({name})")
    if new["return"] != old["return"] and (path, "return") not in allowed:
        problems.append(f"annotation changed: {path} -> return: {old['return']} -> {new['return']}")
    return problems


def _class_problems(
    path: str,
    old: Mapping[str, Any],
    new: Mapping[str, Any],
    allowed: Mapping[tuple[str, str], str],
) -> list[str]:
    problems: list[str] = []
    new_fields = new["fields"]
    for index, (name, annotation) in enumerate(old["fields"]):
        if index >= len(new_fields) or new_fields[index][0] != name:
            problems.append(f"field removed or moved: {path}.{name}")
        elif new_fields[index][1] != annotation and (path, name) not in allowed:
            problems.append(
                f"annotation changed: {path}.{name}: {annotation} -> {new_fields[index][1]}"
            )
    for name, kind in old["members"].items():
        if name not in new["members"]:
            problems.append(f"member removed: {path}.{name}")
        elif new["members"][name] != kind:
            problems.append(f"member kind changed: {path}.{name}: {kind} -> {new['members'][name]}")
    for name, annotation in old["properties"].items():
        new_annotation = new["properties"].get(name, annotation)
        if new_annotation != annotation and (path, name) not in allowed:
            problems.append(f"annotation changed: {path}.{name}: {annotation} -> {new_annotation}")
    if new["equality"] != old["equality"]:
        problems.append(f"equality changed: {path}: {old['equality']} -> {new['equality']}")
    if old["hashable"] and not new["hashable"]:
        problems.append(f"no longer hashable: {path}")
    return problems


def compatibility_problems(
    old: Mapping[str, Any],
    new: Mapping[str, Any],
    allowed: Mapping[tuple[str, str], str] = ALLOWED_ANNOTATION_CHANGES,
) -> list[str]:
    """Return every way in which the interface `new` breaks a caller of the interface `old`.

    The rule of spec §14.10.5: every name, class member, field, card key, knob, stable command,
    option and exit code of `old` exists in `new`; every parameter of `old` exists in the same
    positional order with the same default and a kind that accepts every call the old kind
    accepted; a new parameter has a default; an annotation changes only where `allowed` lists
    it. The provisional namespace and the provisional commands are exempt.
    """
    problems: list[str] = []
    for module, names in old["names"].items():
        if module in PROVISIONAL_MODULES:
            continue
        for name in names:
            if name not in new["names"].get(module, []):
                problems.append(f"name removed: {module}.{name}")
    for path, entry in old["callables"].items():
        if _provisional(path):
            continue
        if path not in new["callables"]:
            problems.append(f"callable removed: {path}")
        else:
            problems += _parameter_problems(path, entry, new["callables"][path], allowed)
    for path, entry in old["classes"].items():
        if _provisional(path):
            continue
        if path not in new["classes"]:
            problems.append(f"class removed: {path}")
        else:
            problems += _class_problems(path, entry, new["classes"][path], allowed)
    old_card, new_card = old["card"], new["card"]
    problems += [f"card key removed: {k}" for k in old_card["keys"] if k not in new_card["keys"]]
    problems += [f"knob removed: {k}" for k in old_card["knobs"] if k not in new_card["knobs"]]
    if new_card["min_readable_schema"] > old_card["schema_version"]:
        problems.append(f"cards of schema {old_card['schema_version']} are no longer readable")
    old_cli, new_cli = old["cli"], new["cli"]
    for option in old_cli["program"]:
        if option not in new_cli["program"]:
            problems.append(f"option removed: insbench {option}")
    for command, options in old_cli["stable"].items():
        if command not in new_cli["stable"]:
            problems.append(f"command removed: insbench {command}")
            continue
        for option in options:
            if option not in new_cli["stable"][command]:
                problems.append(f"option removed: insbench {command} {option}")
    for code in old_cli["exit_codes"]:
        if code not in new_cli["exit_codes"]:
            problems.append(f"exit code removed: {code}")
    return problems


# --- tests --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def snapshot() -> dict[str, Any]:
    return build_snapshot()


def test_public_api_matches_the_snapshot(snapshot: dict[str, Any]) -> None:
    recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    for key in sorted(set(snapshot) | set(recorded)):
        assert snapshot.get(key) == recorded.get(key), (
            f"the public interface differs from {SNAPSHOT.name} in {key!r}: if the change is "
            "intended, run `python -m tests.test_public_api --write` and add a CHANGELOG entry"
        )
    assert SNAPSHOT.read_text(encoding="utf-8") == render(snapshot)


def test_public_api_is_compatible_with_1_0_0(snapshot: dict[str, Any]) -> None:
    if not RELEASED.exists():
        pytest.skip("written by the release pull request")
    released = json.loads(RELEASED.read_text(encoding="utf-8"))
    assert compatibility_problems(released, snapshot) == []


def test_snapshot_covers_the_public_interface(snapshot: dict[str, Any]) -> None:
    # Spot checks of the introspection against spec §14.10.1 and §14.10.3.
    assert snapshot["names"]["insbench"] == insbench.__all__
    assert len(snapshot["names"]["insbench"]) == 15
    assert len(snapshot["names"]["insbench.baselines"]) == 12
    callables, classes = snapshot["callables"], snapshot["classes"]
    assert callables["insbench.Task.evaluate"] == {
        "parameters": [
            ["pred_rate", "POSITIONAL_ONLY", None, "npt.ArrayLike"],
            ["on", "KEYWORD_ONLY", None, "Dataset"],
        ],
        "return": "metrics.Report",
    }
    assert callables["insbench.make_task"]["parameters"][:2] == [
        ["level", "POSITIONAL_OR_KEYWORD", "0", "int"],
        ["n_policies", "KEYWORD_ONLY", "100000", "int"],
    ]
    assert callables["insbench.make_task"]["return"] == "Task"
    assert [p[:2] for p in callables["insbench.evaluate"]["parameters"]] == [
        ["pred_rate", "POSITIONAL_ONLY"],
        ["lambda_true", "KEYWORD_ONLY"],
        ["exposure", "KEYWORD_ONLY"],
        ["claim_count", "KEYWORD_ONLY"],
    ]
    dataset = classes["insbench.Dataset"]
    assert dataset["equality"] == "value"
    assert dataset["hashable"] is False
    assert dataset["fields"] == [
        ["policy_id", "npt.NDArray[np.int64]"],
        ["X", "pd.DataFrame"],
        ["exposure", "npt.NDArray[np.float64]"],
        ["claim_count", "npt.NDArray[np.int64] | None"],
        ["claims", "pd.DataFrame | None"],
        ["start_date", "npt.NDArray[np.datetime64] | None"],
    ]
    assert dataset["members"] == {"from_frame": "classmethod", "to_frame": "method"}
    assert [p[:3] for p in callables["insbench.Dataset"]["parameters"]] == [
        ["policy_id", "POSITIONAL_OR_KEYWORD", None],
        ["X", "POSITIONAL_OR_KEYWORD", None],
        ["exposure", "POSITIONAL_OR_KEYWORD", None],
        ["claim_count", "POSITIONAL_OR_KEYWORD", None],
        ["claims", "POSITIONAL_OR_KEYWORD", "None"],
        ["start_date", "POSITIONAL_OR_KEYWORD", "None"],
    ]
    assert classes["insbench.Task"]["equality"] == "identity"
    assert classes["insbench.Task"]["hashable"] is True
    assert "insbench.Task" not in callables  # constructor not covered
    assert len(classes["insbench.Report"]["fields"]) == 15
    assert len(classes["insbench.Ceilings"]["fields"]) == 6
    assert len(classes["insbench.Card"]["fields"]) == 14
    assert classes["insbench.Card"]["members"]["schema_version"] == "class attribute"
    assert classes["insbench.WorldError"]["bases"] == ["RuntimeError"]
    assert classes["insbench.ReproducibilityWarning"]["bases"] == ["UserWarning"]
    null = classes["insbench.baselines.Null"]
    assert null["members"] == {
        "constant": "property",
        "fit": "method",
        "predict": "method",
        "target": "property",
    }
    lightgbm = classes["insbench.baselines.LightGBMPoisson"]
    assert lightgbm["properties"]["hyperparameters"] == "dict[str, Any]"
    assert "params" not in lightgbm["members"]
    assert "booster" not in lightgbm["members"]  # not covered
    assert callables["insbench.baselines.LightGBMPoisson"]["parameters"] == [
        ["hyperparameters", "VAR_KEYWORD", None, "Any"]
    ]
    assert snapshot["card"]["knobs"] == list(insbench.config.KNOB_NAMES)
    assert snapshot["card"]["keys"][0] == "schema_version"
    cli = snapshot["cli"]
    assert cli["program"] == ["--version"]
    assert cli["stable"]["generate"] == sorted(
        [
            "--out",
            "--level",
            "--n-policies",
            "--dgp-seed",
            "--seed",
            "--set",
            "--format",
            "--overwrite",
        ]
    )
    assert cli["stable"]["levels"] == []
    assert cli["exit_codes"] == [0, 1, 2, 130]


def _synthetic() -> dict[str, Any]:
    return {
        "format": 1,
        "names": {
            "insbench": ["Dataset", "f"],
            "insbench.baselines": ["Null"],
            "insbench.suite": ["load_part"],
        },
        "callables": {
            "insbench.f": {
                "parameters": [
                    ["a", "POSITIONAL_ONLY", None, "int"],
                    ["b", "POSITIONAL_OR_KEYWORD", None, "int"],
                    ["c", "KEYWORD_ONLY", "1.5", "float"],
                ],
                "return": "int",
            },
            "insbench.suite.load_part": {
                "parameters": [["root", "POSITIONAL_OR_KEYWORD", None, "str"]],
                "return": "Dataset",
            },
        },
        "classes": {
            "insbench.Dataset": {
                "bases": ["object"],
                "equality": "value",
                "hashable": False,
                "fields": [["x", "int"], ["y", "str | None"]],
                "members": {"to_frame": "method", "size": "property"},
                "properties": {"size": "int"},
            }
        },
        "card": {
            "schema_version": 4,
            "min_readable_schema": 4,
            "keys": ["schema_version", "level"],
            "knobs": ["target_freq", "exposure_error_rate"],
        },
        "cli": {
            "program": ["--version"],
            "stable": {"generate": ["--level", "--out"], "levels": []},
            "provisional": {"suite": {"build": ["--hidden"]}},
            "exit_codes": [0, 1, 2, 130],
        },
    }


def _parameters(snapshot: dict[str, Any]) -> list[list[Any]]:
    parameters: list[list[Any]] = snapshot["callables"]["insbench.f"]["parameters"]
    return parameters


BREAKS: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "name removed": (lambda s: s["names"]["insbench"].remove("f"), "name removed: insbench.f"),
    "parameter removed": (lambda s: _parameters(s).pop(1), "parameter removed: insbench.f(b)"),
    "default changed": (
        lambda s: _parameters(s)[2].__setitem__(2, "2.0"),
        "default changed: insbench.f(c): 1.5 -> 2.0",
    ),
    "kind narrowed": (
        lambda s: _parameters(s)[1].__setitem__(1, "KEYWORD_ONLY"),
        "kind narrowed: insbench.f(b): POSITIONAL_OR_KEYWORD -> KEYWORD_ONLY",
    ),
    "positional order changed": (
        lambda s: _parameters(s).reverse(),
        "positional order changed: insbench.f",
    ),
    "new parameter without default": (
        lambda s: _parameters(s).append(["d", "KEYWORD_ONLY", None, "int"]),
        "new parameter without default: insbench.f(d)",
    ),
    "field removed": (
        lambda s: s["classes"]["insbench.Dataset"]["fields"].pop(0),
        "field removed or moved: insbench.Dataset.x",
    ),
    "card key removed": (lambda s: s["card"]["keys"].pop(), "card key removed: level"),
    "knob removed": (lambda s: s["card"]["knobs"].pop(), "knob removed: exposure_error_rate"),
    "option removed": (
        lambda s: s["cli"]["stable"]["generate"].remove("--out"),
        "option removed: insbench generate --out",
    ),
    "exit code removed": (lambda s: s["cli"]["exit_codes"].pop(), "exit code removed: 130"),
    "annotation changed and not listed": (
        lambda s: _parameters(s)[0].__setitem__(3, "float"),
        "annotation changed: insbench.f(a): int -> float",
    ),
    "member removed": (
        lambda s: s["classes"]["insbench.Dataset"]["members"].pop("to_frame"),
        "member removed: insbench.Dataset.to_frame",
    ),
    "command removed": (
        lambda s: s["cli"]["stable"].pop("levels"),
        "command removed: insbench levels",
    ),
}

NON_BREAKS: dict[str, Callable[[dict[str, Any]], None]] = {
    "name added": lambda s: s["names"]["insbench"].append("g"),
    "parameter with default added": lambda s: _parameters(s).append(
        ["d", "KEYWORD_ONLY", "None", "int | None"]
    ),
    "kind widened": lambda s: [
        _parameters(s)[0].__setitem__(1, "POSITIONAL_OR_KEYWORD"),
        _parameters(s)[2].__setitem__(1, "POSITIONAL_OR_KEYWORD"),
    ],
    "field appended": lambda s: s["classes"]["insbench.Dataset"]["fields"].append(["z", "int"]),
    "knob appended": lambda s: s["card"]["knobs"].append("new_knob"),
    "card key appended": lambda s: s["card"]["keys"].append("new_key"),
    "member added": lambda s: s["classes"]["insbench.Dataset"]["members"].__setitem__(
        "new", "method"
    ),
    "default added": lambda s: _parameters(s)[1].__setitem__(2, "0"),
    "option added": lambda s: s["cli"]["stable"]["levels"].append("--json"),
    "provisional changed": lambda s: [
        s["names"]["insbench.suite"].clear(),
        s["callables"].pop("insbench.suite.load_part"),
        s["cli"]["provisional"].clear(),
    ],
}


@pytest.mark.parametrize("kind", list(BREAKS))
def test_compatibility_rule_detects_each_kind_of_break(kind: str) -> None:
    old = _synthetic()
    assert compatibility_problems(old, copy.deepcopy(old)) == []
    new = copy.deepcopy(old)
    change, expected = BREAKS[kind]
    change(new)
    problems = compatibility_problems(old, new)
    assert any(problem.startswith(expected) for problem in problems), problems


@pytest.mark.parametrize("kind", list(NON_BREAKS))
def test_compatibility_rule_accepts_additions(kind: str) -> None:
    old = _synthetic()
    new = copy.deepcopy(old)
    NON_BREAKS[kind](new)
    assert compatibility_problems(old, new) == []


def test_listed_annotation_changes_are_accepted() -> None:
    old = _synthetic()
    new = copy.deepcopy(old)
    _parameters(new)[0][3] = "int | float"
    new["callables"]["insbench.f"]["return"] = "float"
    new["classes"]["insbench.Dataset"]["fields"][1][1] = "str"
    allowed = {
        ("insbench.f", "a"): "Changed: f accepts floats",
        ("insbench.f", "return"): "Changed: f returns a float",
        ("insbench.Dataset", "y"): "Changed: y is a str",
    }
    assert len(compatibility_problems(old, new)) == 3
    assert compatibility_problems(old, new, allowed) == []


def test_released_snapshot_is_compatible_with_itself(snapshot: dict[str, Any]) -> None:
    assert compatibility_problems(snapshot, copy.deepcopy(snapshot)) == []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tests.test_public_api",
        description="Print, or with --write rewrite, the snapshot of the public interface.",
    )
    parser.add_argument("--write", action="store_true", help=f"rewrite {SNAPSHOT}")
    args = parser.parse_args(argv)
    text = render(build_snapshot())
    if args.write:
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(text, encoding="utf-8")
        print(f"wrote {SNAPSHOT.relative_to(ROOT)}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
