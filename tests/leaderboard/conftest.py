"""Fixtures of the leaderboard tests, and the guard for a tree without ``leaderboard/``.

The source distribution ships ``tests/`` but not ``leaderboard/`` (check D5 of
tools/release_check.py): there this directory is not collected. Nothing here imports
``leaderboard`` at the top level, because pytest imports this file in any case.
"""

import copy
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
"""The root of the repository, or of the unpacked source distribution."""

if not (ROOT / "leaderboard" / "__init__.py").is_file():
    collect_ignore_glob = ["*"]

SUITE = "suite-2027.1"
HEAD = "0123456789abcdef0123456789abcdef01234567"
NOW = datetime(2027, 2, 1, 5, 41, 2, tzinfo=UTC)
KEY = bytes(range(32))
"""The public practice key, used here directly as a ledger key; the only key that may appear."""


def merged(base: Mapping[str, Any], changes: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of `base` with nested `changes`."""
    out = copy.deepcopy(dict(base))
    for key, value in changes.items():
        nested = isinstance(value, Mapping) and isinstance(out.get(key), dict)
        out[key] = merged(out[key], value) if nested else copy.deepcopy(value)
    return out


EVENT = {
    "schema": 1,
    "suite": SUITE,
    "mode": "sweep",
    "pull_request": 17,
    "login": "alice",
    "user_id": 1234567,
    "head_sha": HEAD,
    "outcome": "reserved",
    "codes": [],
    "submission_id": "ridge-glm-v2",
    "result": None,
    "run_id": 51234567890,
    "run_attempt": 1,
    "at": "2027-02-01T05:41:02Z",
}
"""The event of spec §14.9.3."""

RECORD = {
    "schema": 1,
    "suite": SUITE,
    "kind": "submission",
    "revision": 1,
    "supersedes": None,
    "submission": {
        "suite": SUITE,
        "submission_id": "ridge-glm-v2",
        "method": "Ridge GLM",
        "authors": ["A. Author"],
        "team": None,
        "description": "",
        "code_url": None,
        "paper_url": None,
        "track": "blind",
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
    },
    "submitter": {"login": "alice", "id": 1234567},
    "source": {"pull_request": 17, "head_sha": HEAD, "files_sha256": "ab" * 32, "n_files": 2},
    "scores": {
        "hidden": {"frequency": {"L0": {"mean": 0.99, "sd": 0.0, "n_worlds": 1, "n_floored": 0}}},
        "open": {
            "frequency": {
                "L0": {
                    "mean": 0.9871,
                    "sd": 0.0,
                    "n_worlds": 1,
                    "n_floored": 0,
                    "per_world": {"L0-O01": 0.9871},
                }
            }
        },
    },
    "sketch": {
        "L0-H01.frequency.npy": {"mean_log": -2.3061, "values": [0.0991, 0.1012]},
        "L0-O01.frequency.npy": {"mean_log": -2.2503, "values": [0.1044, 0.0987]},
    },
    "derived_auto": [],
    "scorer": {
        "rules": "2027.1-r1",
        "insbench": "1.0.0",
        "numpy": "2.5.3",
        "python": "3.12.12",
        "commit": "f" * 40,
        "lock_sha256": "cd" * 32,
        "run_id": 51234567890,
        "run_attempt": 1,
        "scored_at": "2027-02-01T05:44:10Z",
    },
}
"""The record of spec §14.9.4, unsigned, with one hidden and one open world."""


@pytest.fixture
def event_document() -> Callable[..., dict[str, Any]]:
    """Return a maker of event documents: `EVENT` with changes."""
    return lambda **changes: merged(EVENT, changes)


@pytest.fixture
def record_document() -> Callable[..., dict[str, Any]]:
    """Return a maker of unsigned result records: `RECORD` with nested changes."""

    def make(submission_id: str = "ridge-glm-v2", revision: int = 1, **changes: Any) -> Any:
        base = merged(
            RECORD,
            {
                "revision": revision,
                "supersedes": revision - 1 if revision > 1 else None,
                "submission": {"submission_id": submission_id},
            },
        )
        return merged(base, changes)

    return make


@pytest.fixture
def write_files() -> Callable[[Path, Mapping[str, bytes]], None]:
    """Return a writer of ledger files into a plain directory (no git)."""

    def write(root: Path, files: Mapping[str, bytes]) -> None:
        for path, content in files.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)

    return write
