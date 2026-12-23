"""The deprecation helpers and the deprecated items of insbench (spec §14.11.5, D-176).

Every entry of `insbench._deprecation.REGISTRY` must warn `FutureWarning` with the one text of
the spec and still work, be listed under "Deprecated" in ``CHANGELOG.md`` and in the
deprecation table of ``docs/stability.md``, and be removed in a later major release. At 1.0.0
nothing is deprecated, so the helpers are tested on local dummy objects.
"""

import importlib
import pkgutil
import re
import sys
import types
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import insbench
from insbench import _deprecation
from insbench._deprecation import (
    Deprecation,
    deprecated,
    message,
    module_getattr,
    public_name,
    renamed_parameter,
)

ROOT = Path(__file__).resolve().parents[1]

# A call that uses each deprecated item of insbench, by REGISTRY name; a new deprecation adds
# its call here (the test below fails until it does).
CALLS: dict[str, Callable[[], object]] = {}


def _registry() -> list[Deprecation]:
    """Every deprecation of insbench: the registry after importing every module."""
    for module in pkgutil.walk_packages(insbench.__path__, "insbench."):
        if not module.name.endswith("__main__"):
            importlib.import_module(module.name)
    return list(_deprecation.REGISTRY)


def _major(version: str) -> int:
    match = re.fullmatch(r"(\d+)\.(\d+)", version)
    assert match is not None, version
    return int(match[1])


def changelog_deprecations(text: str) -> str:
    """Return the text of every "Deprecated" section of a changelog."""
    sections = re.findall(r"^### Deprecated\n(.*?)(?=^##|\Z)", text, flags=re.M | re.S)
    return "\n".join(sections)


def stability_rows(text: str) -> list[tuple[str, str, str, str]]:
    """Return the rows of the deprecation table of docs/stability.md."""
    header = "| Name | Deprecated since | Removed in | Use instead |"
    lines = text.splitlines()
    start = lines.index(header) + 2  # the header and its separator
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        name, since, removal, instead = cells
        rows.append((name, since, removal, instead))
    return rows


def test_every_deprecated_item_warns_works_and_is_documented() -> None:
    entries = _registry()
    changelog = changelog_deprecations((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    table = stability_rows((ROOT / "docs" / "stability.md").read_text(encoding="utf-8"))
    assert sorted(table) == sorted(tuple(entry) for entry in entries)
    for entry in entries:
        assert _major(entry.removal) > _major(entry.since), entry
        assert f"`{entry.name}`" in changelog, entry
        assert entry.name in CALLS, f"add a call of {entry.name} to CALLS"
        with pytest.warns(FutureWarning) as caught:
            CALLS[entry.name]()  # still works
        assert [str(w.message) for w in caught] == [message(*entry)]


def test_nothing_is_deprecated_at_1_0() -> None:
    # Spec §14.11.5: nothing was released before 1.0.0. Remove this test with the first
    # deprecation of a 1.x release.
    assert insbench.__version__.startswith("1.0.")
    assert _registry() == []


def test_the_documentation_checkers_read_their_tables() -> None:
    changelog = "## [1.2.0]\n\n### Deprecated\n\n- `insbench.a`: use `insbench.b`.\n\n### Fixed\n"
    assert "`insbench.a`" in changelog_deprecations(changelog)
    assert changelog_deprecations("## [1.2.0]\n\n### Fixed\n\n- `insbench.a`\n") == ""
    stability = (
        "## Deprecation\n\n| Name | Deprecated since | Removed in | Use instead |\n"
        "| --- | --- | --- | --- |\n| `insbench.a` | 1.2 | 2.0 | `insbench.b` |\n\ntext\n"
    )
    assert stability_rows(stability) == [("insbench.a", "1.2", "2.0", "insbench.b")]


# --- the helpers on dummy objects ---------------------------------------------------------------


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> list[Deprecation]:
    """A fresh registry, so that the dummy deprecations stay out of the package's."""
    fresh: list[Deprecation] = []
    monkeypatch.setattr(_deprecation, "REGISTRY", fresh)
    return fresh


def test_the_text_has_one_form() -> None:
    assert message("insbench.Task.old", "1.2", "2.0", "insbench.Task.new") == (
        "insbench: `insbench.Task.old` is deprecated since 1.2 and will be removed in 2.0; "
        "use `insbench.Task.new`."
    )


def test_public_names_of_insbench_objects() -> None:
    assert public_name("insbench.task", "Task.evaluate") == "insbench.Task.evaluate"
    assert public_name("insbench.metrics", "evaluate") == "insbench.evaluate"
    assert public_name("insbench.baselines.lgbm", "LightGBMPoisson") == (
        "insbench.baselines.LightGBMPoisson"
    )
    assert public_name("insbench", "make_task") == "insbench.make_task"
    assert public_name("tests.dummy", "f") == "tests.dummy.f"


def test_deprecated_function_method_and_property(registry: list[Deprecation]) -> None:
    @deprecated(since="1.2", removal="2.0", instead="new_function")
    def old_function(x: int, *, y: int = 1) -> int:
        """Old."""
        return x + y

    class Thing:
        @deprecated(since="1.3", removal="2.0", instead="Thing.new")
        def old(self, x: int) -> int:
            return 2 * x

        @property
        @deprecated(since="1.4", removal="3.0", instead="Thing.size")
        def length(self) -> int:
            return 7

    here = f"{__name__}.test_deprecated_function_method_and_property.<locals>"
    assert registry == [
        Deprecation(f"{here}.old_function", "1.2", "2.0", "new_function"),
        Deprecation(f"{here}.Thing.old", "1.3", "2.0", "Thing.new"),
        Deprecation(f"{here}.Thing.length", "1.4", "3.0", "Thing.size"),
    ]
    assert old_function.__name__ == "old_function"
    assert old_function.__doc__ == "Old."
    calls: list[Callable[[], Any]] = [
        lambda: old_function(1, y=2),
        lambda: Thing().old(3),
        lambda: Thing().length,
    ]
    for entry, call, value in zip(registry, calls, [3, 6, 7], strict=True):
        with pytest.warns(FutureWarning) as caught:
            assert call() == value  # still works
        assert [str(w.message) for w in caught] == [message(*entry)]
        assert caught[0].filename == __file__  # stacklevel=2: the caller, in this file


def test_the_warning_points_at_the_caller(registry: list[Deprecation]) -> None:
    @deprecated(since="1.2", removal="2.0", instead="new")
    def old() -> int:
        return 1

    class Thing:
        @property
        @deprecated(since="1.2", removal="2.0", instead="Thing.size")
        def length(self) -> int:
            return 7

    line = sys._getframe().f_lineno + 2
    with pytest.warns(FutureWarning) as caught:
        old()
    assert caught[0].filename == __file__
    assert caught[0].lineno == line
    thing = Thing()
    line = sys._getframe().f_lineno + 2
    with pytest.warns(FutureWarning) as caught:
        _ = thing.length
    assert caught[0].filename == __file__
    assert caught[0].lineno == line


def test_renamed_parameter(registry: list[Deprecation]) -> None:
    @renamed_parameter("old_name", "new_name", since="1.2", removal="2.0")
    def function(x: int, *, new_name: int = 0) -> int:
        return x + new_name

    name = f"{__name__}.test_renamed_parameter.<locals>.function"
    assert registry == [Deprecation(f"{name}(old_name=...)", "1.2", "2.0", f"{name}(new_name=...)")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert function(1, new_name=2) == 3  # the new name does not warn
        assert function(1) == 1
    line = sys._getframe().f_lineno + 2
    with pytest.warns(FutureWarning) as caught:
        assert function(1, old_name=5) == 6
    assert [str(w.message) for w in caught] == [message(*registry[0])]
    assert caught[0].filename == __file__
    assert caught[0].lineno == line
    with pytest.raises(TypeError, match="got both 'old_name' and 'new_name'"):
        function(1, old_name=5, new_name=2)


def test_module_getattr(registry: list[Deprecation], monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("insbench_dummy")
    module.__getattr__ = module_getattr(  # type: ignore[method-assign]
        "insbench_dummy",
        {
            "old_make_task": ("insbench.make_task", "1.2", "2.0"),
            "old_baseline": ("insbench.baselines.Null", "1.3", "2.0"),
        },
    )
    monkeypatch.setitem(sys.modules, "insbench_dummy", module)
    assert registry == [
        Deprecation("insbench_dummy.old_make_task", "1.2", "2.0", "insbench.make_task"),
        Deprecation("insbench_dummy.old_baseline", "1.3", "2.0", "insbench.baselines.Null"),
    ]
    import insbench.baselines

    line = sys._getframe().f_lineno + 2
    with pytest.warns(FutureWarning) as caught:
        assert module.old_make_task is insbench.make_task
    assert [str(w.message) for w in caught] == [message(*registry[0])]
    assert caught[0].filename == __file__
    assert caught[0].lineno == line
    with pytest.warns(FutureWarning, match="insbench_dummy.old_baseline"):
        assert module.old_baseline is insbench.baselines.Null
    with pytest.raises(AttributeError, match="has no attribute 'other'"):
        _ = module.other
    assert not hasattr(module, "other")


def test_module_getattr_resolution_errors(registry: list[Deprecation]) -> None:
    getattr_ = module_getattr("m", {"a": ("insbench.no_such_name", "1.2", "2.0")})
    with pytest.warns(FutureWarning), pytest.raises(AttributeError, match="no_such_name"):
        getattr_("a")
    getattr_ = module_getattr("m", {"b": ("no_such_package.thing", "1.2", "2.0")})
    with pytest.warns(FutureWarning), pytest.raises(ImportError, match="cannot resolve"):
        getattr_("b")
