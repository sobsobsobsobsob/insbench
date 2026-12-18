from importlib.metadata import version

import insbench


def test_version_matches_metadata():
    assert insbench.__version__ == version("insbench")


def test_public_namespace_is_minimal():
    # spec §14.10.1: the 15 entries of insbench.__all__, in this order
    assert insbench.__all__ == [
        "Calibration",
        "Card",
        "Ceilings",
        "Dataset",
        "Report",
        "ReproducibilityWarning",
        "Task",
        "WorldError",
        "__version__",
        "evaluate",
        "evaluate_pure_premium",
        "evaluate_severity",
        "list_levels",
        "make_task",
        "postcode_table",
    ]
    public = {name for name in vars(insbench) if not name.startswith("_")}
    # the submodules are attributes of the package once imported; they are not exported
    assert public - set(insbench.__all__) <= {
        "baselines",
        "card",
        "ceilings",
        "claims",
        "cli",
        "components",
        "config",
        "corruption",
        "geography",
        "metrics",
        "missingness",
        "portfolio",
        "rng",
        "severity",
        "suite",
        "task",
        "timeline",
        "world",
    }


def test_package_docstring_declares_the_internal_modules():
    # spec §14.10.1: every module other than insbench and insbench.baselines is internal
    doc = insbench.__doc__
    assert doc is not None
    text = " ".join(doc.split())
    assert "Every other module is internal" in text
    for name in insbench.__all__:
        if name != "__version__":
            assert f"`{name}`" in text, name
    assert "`insbench.baselines`" in text
