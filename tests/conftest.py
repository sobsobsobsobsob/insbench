import os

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
        "--update-golden",
        action="store_true",
        default=False,
        help="rewrite golden files instead of comparing; record the data change in CHANGELOG",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_slow, run_drift = config.getoption("--runslow"), config.getoption("--rundrift")
    run_v03 = config.getoption("--runv03")
    skip_slow = pytest.mark.skip(reason="statistical test; run with --runslow")
    skip_drift = pytest.mark.skip(reason="drift acceptance (about 0.5-1 h); run with --rundrift")
    skip_v03 = pytest.mark.skip(
        reason="v0.3 acceptance worlds 2000-2019; run with --runv03 once the settings are "
        "recorded (D-098, D-107)"
    )
    for item in items:
        if not run_slow and "slow" in item.keywords:
            item.add_marker(skip_slow)
        if not run_drift and item.get_closest_marker("drift") is not None:
            item.add_marker(skip_drift)
        if not run_v03 and item.get_closest_marker("v03_acceptance") is not None:
            item.add_marker(skip_v03)
