from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pytest

import insbench

from ._golden import DATA_DIR, check_golden

GoldenCheck = Callable[[str, Mapping[str, Any]], None]


@pytest.fixture
def golden(request: pytest.FixtureRequest) -> GoldenCheck:
    """Compare columns with ``tests/golden/data/<case>.json``.

    With ``pytest --update-golden`` the file is rewritten instead; record any data
    change in CHANGELOG.md.
    """
    update = bool(request.config.getoption("--update-golden"))
    meta = {"insbench": insbench.__version__, "numpy": np.__version__}

    def check(case: str, columns: Mapping[str, Any]) -> None:
        problems = check_golden(DATA_DIR / f"{case}.json", columns, update=update, meta=meta)
        if problems:
            pytest.fail(f"golden case {case!r} does not match:\n" + "\n".join(problems))

    return check
