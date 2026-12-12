from importlib.metadata import version

import insbench


def test_version_matches_metadata():
    assert insbench.__version__ == version("insbench")


def test_public_namespace_is_minimal():
    assert sorted(insbench.__all__) == sorted(
        ["Card", "Dataset", "Report", "Task", "__version__", "list_levels", "make_task"]
    )
    public = {name for name in vars(insbench) if not name.startswith("_")}
    # the submodules are attributes of the package once imported; they are not exported
    assert public - set(insbench.__all__) <= {
        "baselines",
        "card",
        "claims",
        "components",
        "config",
        "metrics",
        "portfolio",
        "rng",
        "task",
        "world",
    }
