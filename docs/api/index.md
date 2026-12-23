# API reference

The public Python API of insbench 1.x is exactly two export lists and one provisional
namespace (spec §14.10, D-175):

| Namespace | Status | Page |
| --- | --- | --- |
| `insbench` (`insbench.__all__`) | stable | [insbench](insbench.md) |
| `insbench.baselines` (`insbench.baselines.__all__`) | stable | [insbench.baselines](baselines.md) |
| `insbench.suite` | provisional | [insbench.suite](suite.md) |
| the command `insbench` | stable, except `insbench suite` (provisional) | [Command line](cli.md) |

`insbench.suite.__all__` has 11 names; the page also lists the types that appear in their
signatures.

**Stable** names are covered by the contract of [Stability](../stability.md): their parameters
(names, order, kinds, defaults, type annotations), documented return values, the fields and
`to_dict()` keys of the result objects, and the exception classes named in "Raises" sections.
**Provisional** names may change in a minor release; each change is listed in the changelog.

Every other module is internal, whether or not its name starts with an underscore:
`insbench.card`, `insbench.config`, `insbench.metrics`, `insbench.task`, `insbench.cli`,
`insbench.rng`, `insbench.components` and the submodules of `insbench.baselines`, among
others. They can be imported, but they may change in any release; reach every public object
through `insbench`, `insbench.baselines` or `insbench.suite`.

The reference pages render the docstrings of the package. Every example in a docstring is
run by the test suite (`--doctest-modules`), and so is every Python session (`>>>`) on the pages
of this site (`tests/test_docs.py`). The shell examples were run by hand. The scope and the known limitations of what these objects compute
are on the page [Limitations](../limitations.md).
