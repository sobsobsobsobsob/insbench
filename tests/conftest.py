import os
import re
import sys

import numpy as np
import pytest
from hypothesis import HealthCheck, settings

# CI runs hypothesis derandomized so that property tests cannot flake; locally
# the default profile keeps exploring new examples.
settings.register_profile(
    "ci",
    derandomize=True,
    database=None,
    deadline=None,
    print_blob=True,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("dev", deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))

# D-194: the Accelerate builds of numpy 2.1 and 2.2 on macOS set these floating-point flags
# in matmul on finite input (numpy 2.3 and later do not); they carry no information.
SPURIOUS_MATMUL_MESSAGES = (
    "divide by zero encountered in matmul",
    "overflow encountered in matmul",
    "invalid value encountered in matmul",
)


def spurious_matmul_warnings() -> bool:
    """Return whether numpy's matmul may warn spuriously here: macOS and numpy below 2.3."""
    version = re.match(r"(\d+)\.(\d+)", np.__version__)
    return (
        sys.platform == "darwin"
        and version is not None
        and (int(version[1]), int(version[2])) < (2, 3)
    )


def pytest_configure(config: pytest.Config) -> None:
    # By message with a builtin category, as every filter of the suite (D-176, D-194).
    if spurious_matmul_warnings():
        for message in SPURIOUS_MATMUL_MESSAGES:
            config.addinivalue_line("filterwarnings", f"ignore:{message}:RuntimeWarning")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run statistical tests marked slow (nightly CI and before releases)",
    )
    parser.addoption(
        "--rundrift",
        action="store_true",
        default=False,
        help="run the drift acceptance criterion (marked drift, about 0.5-1 h and 5 GB; "
        "nightly CI job drift); it is also marked slow, so it needs --runslow too",
    )
    parser.addoption(
        "--runv03",
        action="store_true",
        default=False,
        help="run the v0.3 acceptance criteria on the pre-registered worlds dgp_seed 2000-2019 "
        "(marked v03_acceptance; also slow, so it needs --runslow too, and --rundrift for the "
        "drift criterion); only once the level-3 preset and the drift settings are fixed and "
        "recorded (D-098, D-107; spec 12.12: fixed before any acceptance run)",
    )
    parser.addoption(
        "--runv04",
        action="store_true",
        default=False,
        help="run the v0.4 acceptance criteria on the pre-registered worlds dgp_seed 3000-3019 "
        "(marked v04_acceptance; also slow, so it needs --runslow too); only once the level-4 "
        "preset is tuned and recorded (D-129, D-139, D-140; spec 13.12)",
    )
    parser.addoption(
        "--runwide",
        action="store_true",
        default=False,
        help="run the acceptance criteria of the wide family (W2, W3, W5 of spec 14.14) on the "
        "reserved worlds dgp_seed 4000-4019 and 10000-10999 (marked wide; also slow, so it needs "
        "--runslow too); only after the registration entry of D-174 step 5",
    )
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="rewrite golden files instead of comparing; record the data change in CHANGELOG",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_slow, run_drift = config.getoption("--runslow"), config.getoption("--rundrift")
    run_v03, run_v04 = config.getoption("--runv03"), config.getoption("--runv04")
    run_wide = config.getoption("--runwide")
    skip_slow = pytest.mark.skip(reason="statistical test; run with --runslow")
    skip_drift = pytest.mark.skip(reason="drift acceptance (about 0.5-1 h); run with --rundrift")
    skip_v03 = pytest.mark.skip(
        reason="v0.3 acceptance worlds 2000-2019; run with --runv03 once the settings are "
        "recorded (D-098, D-107)"
    )
    skip_v04 = pytest.mark.skip(
        reason="v0.4 acceptance worlds 3000-3019; run with --runslow --runv04 once the level-4 "
        "preset is recorded (D-129, D-139, D-140)"
    )
    skip_wide = pytest.mark.skip(
        reason="wide-family acceptance worlds 4000-4019 and 10000-10999; run with --runslow "
        "--runwide after the registration entry (D-174 step 5)"
    )
    for item in items:
        v04 = item.get_closest_marker("v04_acceptance") is not None
        wide = item.get_closest_marker("wide") is not None
        # A v0.4 or wide-family acceptance test needs --runslow even if its slow marker were
        # forgotten.
        if not run_slow and ("slow" in item.keywords or v04 or wide):
            item.add_marker(skip_slow)
        if not run_drift and item.get_closest_marker("drift") is not None:
            item.add_marker(skip_drift)
        if not run_v03 and item.get_closest_marker("v03_acceptance") is not None:
            item.add_marker(skip_v03)
        if not run_v04 and v04:
            item.add_marker(skip_v04)
        if not run_wide and wide:
            item.add_marker(skip_wide)
