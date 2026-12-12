"""Components of the true frequency: ``lin``, ``nonlin`` and ``inter`` (spec §5).

Each component is a function of the features that has mean 0 and standard
deviation 1 on the world's reference sample; ``nonlin`` is orthogonal there to
the linear design, and ``inter`` to the linear design, to ``nonlin`` and to
every additive function of its features (D-016). `insbench.world` draws the
components and combines them into the true frequency.

The modules are internal: only what `insbench.world` re-exports through a
`World` is meant to be used outside the package.
"""

from insbench.components._features import FeatureView, Reference, Spline
from insbench.components._numerics import WorldError
from insbench.components.inter import InterComponent, InterTerm, build_inter
from insbench.components.lin import LinComponent, build_lin
from insbench.components.nonlin import NonlinComponent, SmoothShape, StepShape, build_nonlin

__all__ = [
    "FeatureView",
    "InterComponent",
    "InterTerm",
    "LinComponent",
    "NonlinComponent",
    "Reference",
    "SmoothShape",
    "Spline",
    "StepShape",
    "WorldError",
    "build_inter",
    "build_lin",
    "build_nonlin",
]
