"""The verified numpy releases and `ReproducibilityWarning` (spec §14.11.4, D-176).

Also the conditional filter of the spurious matmul warnings of numpy 2.1 and 2.2 on macOS
(D-194, ``tests/conftest.py``).
"""

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import insbench
import insbench._numpy
import insbench.task
from insbench import ReproducibilityWarning, make_task
from insbench._numpy import VERIFIED_NUMPY, check_numpy
from tests.conftest import SPURIOUS_MATMUL_MESSAGES, spurious_matmul_warnings

ROOT = Path(__file__).resolve().parents[1]
# The pytest filter of pyproject.toml, by message with a builtin category (D-176).
FILTER = "default:numpy .* is not a verified numpy:UserWarning"


def _running_pair() -> tuple[int, int]:
    match = re.match(r"(\d+)\.(\d+)", np.__version__)
    assert match is not None
    return int(match[1]), int(match[2])


def _reproducibility_warnings(
    caught: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [w for w in caught if issubclass(w.category, ReproducibilityWarning)]


@pytest.fixture
def fresh(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """A process in which `check_numpy` has not warned yet."""
    monkeypatch.setattr(insbench._numpy, "_warned", False)
    return monkeypatch


def test_running_numpy_is_verified() -> None:
    major, minor = _running_pair()
    if (major, minor) not in VERIFIED_NUMPY:
        pytest.fail(
            f"numpy {major}.{minor} passes the golden tests here: add ({major}, {minor}) to "
            "VERIFIED_NUMPY and to docs/stability.md in a patch release"
        )


def test_verified_list_is_sorted_pairs() -> None:
    assert VERIFIED_NUMPY
    assert all(
        isinstance(pair, tuple) and len(pair) == 2 and all(type(x) is int for x in pair)
        for pair in VERIFIED_NUMPY
    )
    assert list(VERIFIED_NUMPY) == sorted(set(VERIFIED_NUMPY))


def test_verified_list_matches_the_docs() -> None:
    text = (ROOT / "docs" / "stability.md").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.startswith("Verified numpy releases: ")]
    assert len(lines) == 1, lines
    match = re.fullmatch(
        r"Verified numpy releases: (.+?)( \(macOS arm64 only, CI pending\))?\.", lines[0]
    )
    assert match is not None, lines[0]
    listed = [tuple(int(x) for x in pair.split(".")) for pair in match[1].split(", ")]
    assert listed == list(VERIFIED_NUMPY)


def test_unverified_numpy_warns_once(fresh: pytest.MonkeyPatch) -> None:
    expected_data = make_task(0, n_policies=300, dgp_seed=0, seed=0).data  # verified: no warning
    fresh.setattr(np, "__version__", "9.9.0")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = make_task(0, n_policies=300, dgp_seed=0, seed=0)
        second = make_task(0, n_policies=300, dgp_seed=0, seed=0)
    found = _reproducibility_warnings(caught)
    assert len(found) == 1
    assert caught == found  # nothing else warns
    message = str(found[0].message)
    assert message == (
        f"numpy 9.9.0 is not a verified numpy version for insbench {insbench.__version__} "
        f"(verified: {', '.join(f'{a}.{b}' for a, b in VERIFIED_NUMPY)}); generated data may "
        "differ from the reference data, see docs/stability.md"
    )
    assert re.match(FILTER.split(":")[1], message)  # the pyproject filter catches it
    assert found[0].category is ReproducibilityWarning
    assert issubclass(ReproducibilityWarning, UserWarning)
    assert found[0].filename == __file__  # stacklevel=3: the caller of make_task
    # The data is generated as usual.
    assert first.data == expected_data
    assert second.data == expected_data
    assert insbench._numpy._warned


@pytest.mark.parametrize("version", ["9.9.0", "2.0.2", "1.26.4", "3.0.0rc1", "unknown", ""])
def test_check_numpy_warns_outside_the_list(fresh: pytest.MonkeyPatch, version: str) -> None:
    fresh.setattr(np, "__version__", version)
    with pytest.warns(ReproducibilityWarning, match=f"^numpy {re.escape(version)} is not a"):
        check_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_numpy()  # once per process


@pytest.mark.parametrize(
    "suffix", [".0", ".7", ".0rc1", ".0.dev0", ".0+local", "rc1", ".99.1"], ids=str
)
def test_check_numpy_never_warns_inside_the_list(fresh: pytest.MonkeyPatch, suffix: str) -> None:
    for major, minor in VERIFIED_NUMPY:
        fresh.setattr(np, "__version__", f"{major}.{minor}{suffix}")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_numpy()
        assert not insbench._numpy._warned


def test_make_task_checks_before_any_draw(fresh: pytest.MonkeyPatch) -> None:
    # check_numpy runs once per make_task, after the arguments are validated and before the
    # world is built: an invalid call raises without warning, a valid one warns.
    fresh.setattr(np, "__version__", "9.9.0")
    calls: list[str] = []
    fresh.setattr("insbench.task.check_numpy", lambda: calls.append("check"))
    with pytest.raises(ValueError, match="n_policies"):
        make_task(0, n_policies=0)
    assert calls == []
    original = insbench.task.build_world

    def build_world(*args: object, **kwargs: object) -> object:
        calls.append("world")
        return original(*args, **kwargs)

    fresh.setattr("insbench.task.build_world", build_world)
    make_task(0, n_policies=200)
    assert calls == ["check", "world"]


def test_no_warning_filter_of_the_run_names_an_insbench_category(
    request: pytest.FixtureRequest,
) -> None:
    # D-176: the filters in force (pyproject.toml and those that conftest.py adds) go by message
    # with a builtin category; tests/test_hygiene.py checks the files.
    entries = request.config.getini("filterwarnings")
    assert FILTER in entries
    categories = [parts[2].strip() for entry in entries if len(parts := entry.split(":")) > 2]
    assert [c for c in categories if c.startswith("insbench")] == []
    assert set(categories) <= {"UserWarning", "RuntimeWarning"}


def test_spurious_matmul_filter_only_where_numpy_needs_it(request: pytest.FixtureRequest) -> None:
    # D-194: the three matmul messages are ignored only on macOS with numpy below 2.3.
    pair = _running_pair()
    assert spurious_matmul_warnings() == (sys.platform == "darwin" and pair < (2, 3))
    entries = request.config.getini("filterwarnings")
    added = [entry for entry in entries if "encountered in matmul" in entry]
    expected = [f"ignore:{message}:RuntimeWarning" for message in SPURIOUS_MATMUL_MESSAGES]
    assert added == (expected if spurious_matmul_warnings() else [])


def test_spurious_matmul_filter_keeps_other_messages() -> None:
    # The filter names the matmul messages exactly: the same flags elsewhere still raise.
    with pytest.raises(RuntimeWarning, match="divide by zero encountered in divide"):
        np.array([1.0]) / np.array([0.0])
    with pytest.raises(RuntimeWarning, match="overflow encountered in exp"):
        np.exp(np.array([1000.0]))
