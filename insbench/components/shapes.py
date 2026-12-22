r"""Shared pieces of the wide family of worlds (spec §14.2.3-§14.2.5; internal).

Under the knob ``world_structure = "wide"`` (spec §14.2.1) a world draws its
*structure* from new sub-streams of ``dgp_seed``: which features act, which
shape family each monotone feature of ``nonlin`` follows and where the
driver-age valley bends. This module holds what the builders of ``lin`` and
``nonlin`` share and draws nothing itself (the streams are read by the
builders, so a stream spy on `insbench.components.lin` and
`insbench.components.nonlin` sees every draw):

* the uniform and log-uniform maps of a uniform :math:`x \in [0, 1)`,
  :math:`\operatorname{u}(a, b; x) = a + (b - a)\,x` (`uniform_at`) and
  :math:`\operatorname{lu}(a, b; x) = a \exp(x \log(b/a))` (`log_uniform_at`),
  on Python floats;
* the data range :math:`[t_{01}, t_{99}]` of a numeric feature on the
  reference sample (`data_range`): the shapes act there, not on the logical
  range, since 64 % of the policies have bonus-malus 50 and a shape that bends
  where no policy is would be standardised into a spike (D-027);
* `AnchorSpec`, the drawn anchor of one smooth feature (activity, family,
  parameters), its draw from seven uniforms (`draw_anchor`) and its curve
  (`anchor_curve`);
* the core features (`CORE_FEATURES`), the activity probability
  (`WIDE_ACTIVITY`), the shape families (`FAMILIES`) and their parameter
  ranges, all provisional (spec §14.2.10) until the registration entry of spec
  §14.2.11, step 5;
* `check_world_structure`, the check of the builders' keyword
  ``world_structure``.

The monotone families act on :math:`u = \min(\max((t - t_{01}) / (t_{99} -
t_{01}), 0), 1)`:

==========  ===========================================  ==============================
family      :math:`g(u)`                                 parameters (card names)
==========  ===========================================  ==============================
anchor      the v0.4 anchor of the feature (§5.3)        none
convex      :math:`u^p`                                  ``power`` :math:`p`
concave     :math:`1 - (1 - u)^p`                        ``power`` :math:`p`
sigmoid     :math:`1 / (1 + e^{-(u - m)/w})`             ``centre`` :math:`m`, ``width`` :math:`w`
hinge       :math:`\max(0, u - m)`                       ``start`` :math:`m`
cap         :math:`\min(u, m)`                           ``end`` :math:`m`
==========  ===========================================  ==============================

The anchor of the world is :math:`+g` for an increasing feature and :math:`-g`
for a decreasing one. The valley of ``driver_age`` (family ``"valley"``) is

.. math::

    a(A) = e^{-(A - 18)/\tau} + \rho\, \max\Big(0, \frac{A - A_r}{90 - A_r}\Big)^{q}

with ``tau`` :math:`\tau`, ``onset`` :math:`A_r`, ``power`` :math:`q` and
``rise`` :math:`\rho`; the v0.4 anchor (:math:`\tau = 8`, :math:`A_r = 30`,
:math:`q = 2`, :math:`\rho = 1`) lies inside the band. The anchor is only the
target of the least-squares fit of the spline (`insbench.components.nonlin`):
after the noise and the shape constraint the world's function is the spline,
which the card stores; the card's ``anchors`` describe what was fitted.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from insbench.components._features import Reference
from insbench.components._numerics import DRIFT_TARGET, FloatArray, WorldError
from insbench.config import _as_world_structure
from insbench.portfolio import NUMERIC_FEATURES, transform

__all__ = [
    "CAP_RANGE",
    "CORE_FEATURES",
    "DATA_RANGE_PERCENT",
    "FAMILIES",
    "HINGE_RANGE",
    "N_SHAPE_UNIFORMS",
    "PARAMETERS",
    "POWER_RANGE",
    "SIGMOID_CENTRE_RANGE",
    "SIGMOID_WIDTH_RANGE",
    "VALLEY_FAMILY",
    "VALLEY_ONSET_RANGE",
    "VALLEY_POWER_RANGE",
    "VALLEY_RISE_RANGE",
    "VALLEY_TAU_RANGE",
    "WIDE_ACTIVITY",
    "AnchorSpec",
    "anchor_curve",
    "check_base",
    "check_world_structure",
    "data_range",
    "draw_anchor",
    "log_uniform_at",
    "uniform_at",
]

CORE_FEATURES: Final[tuple[str, ...]] = ("driver_age", "bonus_malus")
"""Features whose ``lin`` effect is always active: the only guaranteed directions (prov.)."""

WIDE_ACTIVITY: Final[float] = 0.9
"""Probability that a feature outside the core acts (``lin``; monotone ``nonlin``) (prov.)."""

FAMILIES: Final[tuple[str, ...]] = ("anchor", "convex", "concave", "sigmoid", "hinge", "cap")
"""Shape families of a monotone smooth feature, each drawn with probability 1/6 (prov.)."""

VALLEY_FAMILY: Final[str] = "valley"
"""The family name of the driver-age valley in the card."""

DATA_RANGE_PERCENT: Final[tuple[int, int]] = (1, 99)
"""Percentages of the policies of ``R`` that define :math:`Q_{01}` and :math:`Q_{99}` (prov.)."""

POWER_RANGE: Final[tuple[float, float]] = (1.5, 4.0)
"""Range of the power :math:`p` of ``convex`` and ``concave`` (log-uniform; prov.)."""

SIGMOID_CENTRE_RANGE: Final[tuple[float, float]] = (0.2, 0.8)
"""Range of the centre :math:`m` of ``sigmoid`` (uniform; prov.)."""

SIGMOID_WIDTH_RANGE: Final[tuple[float, float]] = (0.03, 0.15)
"""Range of the width :math:`w` of ``sigmoid`` (log-uniform; prov.)."""

HINGE_RANGE: Final[tuple[float, float]] = (0.2, 0.7)
"""Range of the start :math:`m` of ``hinge`` (uniform; prov.)."""

CAP_RANGE: Final[tuple[float, float]] = (0.3, 0.8)
"""Range of the end :math:`m` of ``cap`` (uniform; prov.)."""

VALLEY_TAU_RANGE: Final[tuple[float, float]] = (5.0, 11.0)
r"""Range of the decay :math:`\tau` of the valley (log-uniform; prov.)."""

VALLEY_ONSET_RANGE: Final[tuple[float, float]] = (30.0, 45.0)
"""Range of the onset age :math:`A_r` of the valley's rise (uniform; prov.)."""

VALLEY_POWER_RANGE: Final[tuple[float, float]] = (1.5, 3.0)
"""Range of the power :math:`q` of the valley's rise (uniform; prov.)."""

VALLEY_RISE_RANGE: Final[tuple[float, float]] = (0.5, 1.5)
r"""Range of the height :math:`\rho` of the valley's rise (log-uniform; prov.)."""

N_SHAPE_UNIFORMS: Final[int] = 7
"""Uniforms per smooth feature and candidate: activity, family, four parameters, one spare."""

PARAMETERS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "anchor": (),
        "convex": ("power",),
        "concave": ("power",),
        "sigmoid": ("centre", "width"),
        "hinge": ("start",),
        "cap": ("end",),
        VALLEY_FAMILY: ("tau", "onset", "power", "rise"),
    }
)
"""The parameters of every family, in the order of the card."""

_VALLEY_START: Final[float] = 18.0
_VALLEY_END: Final[float] = 90.0


def uniform_at(low: float, high: float, x: float) -> float:
    r"""Return :math:`\operatorname{u}(a, b; x) = a + (b - a)\,x` on Python floats.

    Examples
    --------
    >>> from insbench.components.shapes import uniform_at
    >>> uniform_at(30.0, 45.0, 0.5)
    37.5
    """
    return low + (high - low) * x


def log_uniform_at(low: float, high: float, x: float) -> float:
    r"""Return :math:`\operatorname{lu}(a, b; x) = a \exp(x \log(b/a))` on Python floats.

    A log-uniform variate on :math:`[a, b)` for a uniform :math:`x \in [0, 1)`.

    Examples
    --------
    >>> from insbench.components.shapes import log_uniform_at
    >>> log_uniform_at(0.15, 1.5, 0.0), round(log_uniform_at(0.15, 1.5, 0.5), 12)
    (0.15, 0.474341649025)
    """
    return low * math.exp(x * math.log(high / low))


def check_world_structure(value: object) -> str:
    """Validate the keyword ``world_structure`` of a builder and return it as a ``str``.

    Raises
    ------
    TypeError
        If `value` is not a ``str``.
    ValueError
        If `value` is not ``"narrow"`` or ``"wide"``; the message names the
        closest value (the messages of the knob, spec §14.2.1).

    Examples
    --------
    >>> from insbench.components.shapes import check_world_structure
    >>> check_world_structure("wide")
    'wide'
    >>> check_world_structure("Wide")
    Traceback (most recent call last):
        ...
    ValueError: world_structure must be 'narrow' or 'wide', got 'Wide' (did you mean 'wide'?)
    """
    return _as_world_structure(value)


def check_base(base: object, *, target: str, world_structure: str) -> bool:
    """Check the keyword ``base`` of a builder against its target and structure (spec §14.2.7).

    ``base`` (the base world's component) is required exactly for the drift
    world of a wide world, which shares the base world's structure.

    Returns
    -------
    bool
        Whether `base` is required (and so given).

    Raises
    ------
    ValueError
        If `base` is given where it is not required, or missing where it is.

    Examples
    --------
    >>> from insbench.components.shapes import check_base
    >>> check_base(None, target="drift", world_structure="narrow")
    False
    >>> check_base(None, target="drift", world_structure="wide")
    Traceback (most recent call last):
        ...
    ValueError: the drift world of a wide world shares the base structure: pass base (spec §14.2.7)
    """
    required = target == DRIFT_TARGET and world_structure == "wide"
    if base is None and required:
        raise ValueError(
            "the drift world of a wide world shares the base structure: pass base (spec §14.2.7)"
        )
    if base is not None and not required:
        raise ValueError("base is only for the drift world of a wide world")
    return required


def data_range(reference: Reference, feature: str) -> tuple[float, float]:
    r"""Return :math:`(t_{01}, t_{99})`, the data range of a numeric feature on ``R``.

    With :math:`v_1 < \dots < v_m` the distinct raw values of `feature` on
    the reference sample and :math:`C(v)` the number of its policies with a
    value :math:`\le v`, in integer arithmetic,
    :math:`Q_{01} = \min\{v_i : 100\, C(v_i) \ge n_R\}`,
    :math:`Q_{99} = \min\{v_i : 100\, C(v_i) \ge 99\, n_R\}` and
    :math:`t_{01}, t_{99}` their transforms (spec §14.2.3).

    Raises
    ------
    ValueError
        If `feature` is not a numeric feature of the truth.
    WorldError
        If :math:`t_{99} \le t_{01}` (an empty data range).

    Examples
    --------
    >>> from insbench.components import Reference
    >>> from insbench.components.shapes import data_range
    >>> from insbench.world import reference_sample
    >>> reference = Reference(*reference_sample(7, n_ref=2_000))
    >>> low, high = data_range(reference, "driver_age")
    >>> 18.0 <= low < high <= 90.0
    True
    """
    if feature not in NUMERIC_FEATURES:
        raise ValueError(f"{feature!r} is not a numeric feature of the truth")
    values, counts = reference.distinct(feature)
    scaled = 100 * np.cumsum(counts)  # 100 C(v_i), exact in int64
    total = int(counts.sum())
    low_percent, high_percent = DATA_RANGE_PERCENT
    first = int(np.searchsorted(scaled, low_percent * total, side="left"))
    last = int(np.searchsorted(scaled, high_percent * total, side="left"))
    low, high = (float(value) for value in transform(feature, values[[first, last]]))
    if not high > low:
        raise WorldError(f"the data range of {feature!r} on the reference sample is empty")
    return low, high


@dataclass(frozen=True, eq=False)
class AnchorSpec:
    """The drawn anchor of one smooth feature of a wide ``nonlin`` component.

    Parameters
    ----------
    active : bool
        Whether the shape acts: an inactive shape is built in full and enters
        with weight 0. Always true for the valley.
    family : str
        One of `FAMILIES`, or ``"valley"`` (`VALLEY_FAMILY`) for
        ``driver_age``.
    parameters : mapping of str to float
        Exactly the parameters of the family (`PARAMETERS`), finite.

    Raises
    ------
    TypeError, ValueError
        If a field has the wrong type or value.
    """

    active: bool
    family: str
    parameters: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.active, bool | np.bool_):
            raise TypeError(f"active must be a bool, got {type(self.active).__name__}")
        object.__setattr__(self, "active", bool(self.active))
        if not isinstance(self.family, str) or self.family not in PARAMETERS:
            raise ValueError(
                f"unknown shape family {self.family!r}; expected one of "
                f"{(*FAMILIES, VALLEY_FAMILY)}"
            )
        if not isinstance(self.parameters, Mapping):
            raise TypeError(f"parameters must be a mapping, got {type(self.parameters).__name__}")
        names = PARAMETERS[self.family]
        if len(self.parameters) != len(names) or set(self.parameters) != set(names):
            raise ValueError(
                f"the family {self.family!r} has the parameters {names}, got "
                f"{tuple(self.parameters)}"
            )
        values = {}
        for name in names:
            value = self.parameters[name]
            if isinstance(value, bool) or not isinstance(value, int | float | np.floating):
                raise TypeError(f"the parameter {name!r} must be a real number, got {value!r}")
            if not math.isfinite(float(value)):
                raise ValueError(f"the parameter {name!r} must be finite, got {value!r}")
            values[name] = float(value)
        if self.family == VALLEY_FAMILY and not self.active:
            raise ValueError("the driver-age valley is always active")
        object.__setattr__(self, "parameters", MappingProxyType(values))

    def to_dict(self) -> dict[str, Any]:
        """Return the card entry ``{"active", "family", "parameters"}`` (inverse: `from_dict`)."""
        return {"active": self.active, "family": self.family, "parameters": dict(self.parameters)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AnchorSpec":
        """Rebuild the anchor from `to_dict` output."""
        return cls(
            active=data["active"], family=data["family"], parameters=dict(data["parameters"])
        )


def draw_anchor(shape: str, uniforms: FloatArray) -> AnchorSpec:
    r"""Turn the seven uniforms :math:`v_0, \dots, v_6` of one candidate into an anchor.

    Parameters
    ----------
    shape : str
        The class of the feature: ``"increasing"``, ``"decreasing"`` or
        ``"valley"`` (`insbench.components.nonlin.TARGET_SHAPES`).
    uniforms : numpy.ndarray
        `N_SHAPE_UNIFORMS` numbers in ``[0, 1)``.

    Returns
    -------
    AnchorSpec
        A valley (``driver_age``): always active, :math:`\tau =
        \operatorname{lu}(5, 11; v_2)`, :math:`A_r = \operatorname{u}(30, 45;
        v_3)`, :math:`q = \operatorname{u}(1.5, 3; v_4)`, :math:`\rho =
        \operatorname{lu}(0.5, 1.5; v_5)`; :math:`v_0`, :math:`v_1` and
        :math:`v_6` are drawn and unused. A monotone feature: active iff
        :math:`v_0 <` `WIDE_ACTIVITY`, family ``FAMILIES[min(floor(6 v_1),
        5)]``, parameters from :math:`v_2` (and :math:`v_3` for the width of
        ``sigmoid``) as in the table of the module docstring.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components.shapes import draw_anchor
    >>> spec = draw_anchor("increasing", np.array([0.1, 0.55, 0.5, 0.0, 0.0, 0.0, 0.0]))
    >>> spec.active, spec.family, dict(spec.parameters)
    (True, 'sigmoid', {'centre': 0.5, 'width': 0.03})
    >>> draw_anchor("valley", np.full(7, 0.0)).parameters["onset"]
    30.0
    """
    values = [float(value) for value in np.asarray(uniforms, dtype=np.float64)]
    if len(values) != N_SHAPE_UNIFORMS:
        raise ValueError(f"expected {N_SHAPE_UNIFORMS} uniforms, got {len(values)}")
    if shape == "valley":
        parameters = {
            "tau": log_uniform_at(*VALLEY_TAU_RANGE, values[2]),
            "onset": uniform_at(*VALLEY_ONSET_RANGE, values[3]),
            "power": uniform_at(*VALLEY_POWER_RANGE, values[4]),
            "rise": log_uniform_at(*VALLEY_RISE_RANGE, values[5]),
        }
        return AnchorSpec(active=True, family=VALLEY_FAMILY, parameters=parameters)
    if shape not in ("increasing", "decreasing"):
        raise ValueError(f"unknown shape class {shape!r}")
    active = values[0] < WIDE_ACTIVITY
    family = FAMILIES[min(math.floor(len(FAMILIES) * values[1]), len(FAMILIES) - 1)]
    drawn: dict[str, float] = {}
    if family in ("convex", "concave"):
        drawn = {"power": log_uniform_at(*POWER_RANGE, values[2])}
    elif family == "sigmoid":
        drawn = {
            "centre": uniform_at(*SIGMOID_CENTRE_RANGE, values[2]),
            "width": log_uniform_at(*SIGMOID_WIDTH_RANGE, values[3]),
        }
    elif family == "hinge":
        drawn = {"start": uniform_at(*HINGE_RANGE, values[2])}
    elif family == "cap":
        drawn = {"end": uniform_at(*CAP_RANGE, values[2])}
    return AnchorSpec(active=active, family=family, parameters=drawn)


def _family_curve(
    family: str, parameters: Mapping[str, float]
) -> Callable[[FloatArray], FloatArray]:
    """Return :math:`g(u)` of a monotone family other than ``anchor``."""
    if family == "convex":
        power = parameters["power"]
        return lambda u: np.asarray(u**power, dtype=np.float64)
    if family == "concave":
        power = parameters["power"]
        return lambda u: np.asarray(1.0 - (1.0 - u) ** power, dtype=np.float64)
    if family == "sigmoid":
        centre, width = parameters["centre"], parameters["width"]
        return lambda u: np.asarray(1.0 / (1.0 + np.exp(-(u - centre) / width)), dtype=np.float64)
    if family == "hinge":
        start = parameters["start"]
        return lambda u: np.asarray(np.maximum(0.0, u - start), dtype=np.float64)
    end = parameters["end"]
    return lambda u: np.asarray(np.minimum(u, end), dtype=np.float64)


def anchor_curve(
    spec: AnchorSpec, shape: str, span: tuple[float, float] | None = None
) -> Callable[[FloatArray], FloatArray] | None:
    r"""Return the anchor :math:`t \mapsto a(t)` of a drawn shape, ``None`` for the v0.4 anchor.

    Parameters
    ----------
    spec : AnchorSpec
        The drawn anchor.
    shape : str
        The class of the feature (``"increasing"``, ``"decreasing"`` or
        ``"valley"``): the sign of :math:`g`.
    span : tuple of 2 float, optional
        The data range :math:`(t_{01}, t_{99})` (`data_range`); required for
        every monotone family but ``anchor``.

    Returns
    -------
    callable or None
        ``None`` for the family ``anchor`` (`insbench.components.nonlin.fit_anchor`
        then fits the v0.4 anchor of the feature and target); otherwise the
        valley, or :math:`\pm g(u(t))` with :math:`u` the rescaled argument
        clipped to :math:`[0, 1]`.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components.shapes import AnchorSpec, anchor_curve
    >>> cap = AnchorSpec(active=True, family="cap", parameters={"end": 0.5})
    >>> anchor_curve(cap, "decreasing", (0.0, 10.0))(np.array([0.0, 2.5, 5.0, 20.0])).tolist()
    [-0.0, -0.25, -0.5, -0.5]
    """
    if spec.family == "anchor":
        return None
    parameters = spec.parameters
    if spec.family == VALLEY_FAMILY:
        if shape != "valley":
            raise ValueError(f"a valley anchor needs the class 'valley', got {shape!r}")
        tau, onset = parameters["tau"], parameters["onset"]
        power, rise = parameters["power"], parameters["rise"]

        def valley(t: FloatArray) -> FloatArray:
            late = np.maximum(0.0, (t - onset) / (_VALLEY_END - onset))
            return np.asarray(np.exp(-(t - _VALLEY_START) / tau) + rise * late**power)

        return valley
    if shape not in ("increasing", "decreasing"):
        raise ValueError(f"the family {spec.family!r} needs a monotone class, got {shape!r}")
    if span is None:
        raise ValueError(f"the family {spec.family!r} acts on the data range: pass span")
    low, high = span
    curve = _family_curve(spec.family, parameters)
    sign = 1.0 if shape == "increasing" else -1.0

    def monotone(t: FloatArray) -> FloatArray:
        u = np.clip((np.asarray(t, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
        return np.asarray(sign * curve(u), dtype=np.float64)

    return monotone
