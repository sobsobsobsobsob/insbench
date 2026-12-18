"""Helpers that deprecate a public name, parameter or module attribute (spec §14.11.5).

A stable name is removed only in a major release, after it has been
deprecated for at least two minor releases and at least six months. A
deprecated item keeps working and warns `FutureWarning` with one text (one
line, broken here)::

    insbench: `<name>` is deprecated since <since> and will be removed in <removal>;
    use `<instead>`.

Each helper appends a `Deprecation` to `REGISTRY` when it decorates, so that
``tests/test_deprecation.py`` can check every deprecated item: it warns, it
still works, it is listed under "Deprecated" in ``CHANGELOG.md`` and in the
deprecation table of ``docs/stability.md``. The test suite turns warnings into
errors, so insbench itself cannot use its own deprecated names. At 1.0.0
nothing is deprecated.

This module is internal.
"""

import functools
import importlib
import warnings
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, TypeVar, cast

__all__ = ["REGISTRY", "Deprecation", "deprecated", "module_getattr", "renamed_parameter"]

F = TypeVar("F", bound=Callable[..., Any])


class Deprecation(NamedTuple):
    """One deprecated item: what, since when, until when, and what replaces it."""

    name: str
    """Qualified public name, for example ``"insbench.Task.evaluate"``."""
    since: str
    """The release that deprecates it, ``"1.y"``."""
    removal: str
    """The release that removes it, ``"2.0"``."""
    instead: str
    """The replacement, as text."""


REGISTRY: list[Deprecation] = []
"""Every deprecation declared by the helpers of this module, in the order of declaration."""


def message(name: str, since: str, removal: str, instead: str) -> str:
    """Return the text of the warning of a deprecated item, the one form of spec §14.11.5.

    Examples
    --------
    >>> from insbench._deprecation import message
    >>> print(message("insbench.a", "1.2", "2.0", "insbench.b"))
    insbench: `insbench.a` is deprecated since 1.2 and will be removed in 2.0; use `insbench.b`.
    """
    return (
        f"insbench: `{name}` is deprecated since {since} and will be removed in {removal}; "
        f"use `{instead}`."
    )


def _register(entry: Deprecation) -> Deprecation:
    # The module attribute is looked up at each call, so a test may replace the list.
    REGISTRY.append(entry)
    return entry


def public_name(module: str, qualname: str) -> str:
    """Return the public path of an object defined in `module` under `qualname`.

    The public names of insbench are those of ``insbench`` and
    ``insbench.baselines`` (spec §14.10), defined in internal modules and
    exported by these two packages; any other module keeps its own path.

    Examples
    --------
    >>> from insbench._deprecation import public_name
    >>> public_name("insbench.task", "Task.evaluate")
    'insbench.Task.evaluate'
    >>> public_name("insbench.baselines.null", "Null.constant")
    'insbench.baselines.Null.constant'
    >>> public_name("mypackage.models", "Model.fit")
    'mypackage.models.Model.fit'
    """
    if module == "insbench.baselines" or module.startswith("insbench.baselines."):
        return f"insbench.baselines.{qualname}"
    if module == "insbench" or module.startswith("insbench."):
        return f"insbench.{qualname}"
    return f"{module}.{qualname}"


def _name_of(function: Callable[..., Any]) -> str:
    return public_name(function.__module__, function.__qualname__)


def deprecated(*, since: str, removal: str, instead: str) -> Callable[[F], F]:
    """Deprecate a function, a method or the getter of a property.

    The decorated callable warns `FutureWarning` on every call, with
    ``stacklevel=2`` (the line that calls it, or that reads the property),
    and then does what it did before. Put it under ``@property`` to deprecate
    a property.

    Parameters
    ----------
    since : str
        The release that deprecates the item, ``"1.y"``.
    removal : str
        The release that removes it, ``"2.0"``.
    instead : str
        The replacement, as text (a public name or a short instruction).

    Returns
    -------
    callable
        The decorator.
    """

    def decorate(function: F) -> F:
        entry = _register(Deprecation(_name_of(function), since, removal, instead))
        text = message(*entry)

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            warnings.warn(text, FutureWarning, stacklevel=2)
            return function(*args, **kwargs)

        return cast(F, wrapper)

    return decorate


def renamed_parameter(old: str, new: str, *, since: str, removal: str) -> Callable[[F], F]:
    """Accept a parameter under its old name, by keyword, for a deprecation period.

    A call with ``old=value`` warns `FutureWarning` (``stacklevel=2``) and is
    forwarded as ``new=value``; a call with both names raises ``TypeError``.

    Parameters
    ----------
    old : str
        The former name of the parameter.
    new : str
        Its current name, a parameter of the decorated callable.
    since : str
        The release that renames it, ``"1.y"``.
    removal : str
        The release that stops accepting `old`, ``"2.0"``.

    Returns
    -------
    callable
        The decorator.
    """

    def decorate(function: F) -> F:
        name = _name_of(function)
        entry = _register(Deprecation(f"{name}({old}=...)", since, removal, f"{name}({new}=...)"))
        text = message(*entry)

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if old in kwargs:
                if new in kwargs:
                    raise TypeError(
                        f"{function.__name__}() got both {old!r} and {new!r}; pass only {new!r}"
                    )
                warnings.warn(text, FutureWarning, stacklevel=2)
                kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

        return cast(F, wrapper)

    return decorate


def _resolve(path: str) -> Any:
    """Return the object at a dotted path: the longest importable module, then attributes."""
    parts = path.split(".")
    for stop in range(len(parts), 0, -1):
        name = ".".join(parts[:stop])
        try:
            target: Any = importlib.import_module(name)
        except ModuleNotFoundError as error:
            # Only the absence of this module or of a parent means "an attribute, not a
            # module"; a module that fails on a missing dependency raises as usual.
            missing = error.name or ""
            if name != missing and not name.startswith(f"{missing}."):
                raise
            continue
        for attribute in parts[stop:]:
            target = getattr(target, attribute)
        return target
    raise ImportError(f"cannot resolve {path!r}")


def module_getattr(module: str, moved: Mapping[str, tuple[str, str, str]]) -> Callable[[str], Any]:
    """Return a module ``__getattr__`` (PEP 562) for names that moved or were renamed.

    Reading ``<module>.<name>`` for a name of `moved` warns `FutureWarning`
    (``stacklevel=2``, the line that reads it) and returns the object at its
    replacement path; any other name raises ``AttributeError`` as usual.

    Parameters
    ----------
    module : str
        The public module, for example ``"insbench"``.
    moved : mapping
        ``name -> (replacement path, since, removal)``, for example
        ``{"old": ("insbench.new", "1.2", "2.0")}``.

    Returns
    -------
    callable
        The function to assign to ``__getattr__`` of the module.
    """
    texts: dict[str, tuple[str, str]] = {}
    for name, (replacement, since, removal) in moved.items():
        entry = _register(Deprecation(f"{module}.{name}", since, removal, replacement))
        texts[name] = (message(*entry), replacement)

    def module_attribute(name: str) -> Any:
        if name not in texts:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        text, replacement = texts[name]
        warnings.warn(text, FutureWarning, stacklevel=2)
        return _resolve(replacement)

    return module_attribute
