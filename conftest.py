"""pytest configuration of the doctests collected from the package.

The examples of `PoissonGLM`, `PoissonGAM`, `LightGBMPoisson`, `GammaGLM`,
`LightGBMTweedie` and ``insbench.baselines.gamma.fit_gamma`` fit a model,
which needs the ``baselines`` extra. Without it they are skipped, not failed:
a doctest is skipped when one of its examples names a model or function whose
optional dependency is not installed. The file lives at the repository root so
that it covers ``insbench/`` without being shipped in the wheel.
"""

import importlib.util
import re
from typing import Final

import pytest

REQUIREMENTS: Final[dict[str, tuple[str, ...]]] = {
    "PoissonGLM": ("statsmodels",),
    "PoissonGAM": ("statsmodels", "patsy"),
    "LightGBMPoisson": ("lightgbm",),
    "GammaGLM": ("statsmodels",),
    "LightGBMTweedie": ("lightgbm",),
    "fit_gamma": ("statsmodels",),
}
"""Optional packages each baseline needs, by class or function name."""


def missing_packages(source: str) -> list[str]:
    """Return the optional packages that `source` needs and that are not installed."""
    needed = {
        package
        for model, packages in REQUIREMENTS.items()
        if re.search(rf"\b{re.escape(model)}\b", source)
        for package in packages
    }
    return sorted(package for package in needed if importlib.util.find_spec(package) is None)


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip a doctest that uses a baseline whose optional dependency is missing."""
    if not isinstance(item, pytest.DoctestItem) or item.dtest is None:
        return
    missing = missing_packages("".join(example.source for example in item.dtest.examples))
    if missing:
        pytest.skip(f"needs {', '.join(missing)} (pip install 'insbench[baselines]')")
