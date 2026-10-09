from importlib.metadata import version

import insbench


def test_version_matches_metadata():
    assert insbench.__version__ == version("insbench")


def test_public_namespace_is_minimal():
    assert insbench.__all__ == ["__version__"]
