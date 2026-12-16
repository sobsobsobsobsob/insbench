r"""Component ``postcode``: a spatial random field over the postcodes (spec §12.5).

The postcodes are the cells of the geometry of `insbench.geography`. The
world draws a Gaussian random field :math:`g` on them with variance 1 and the
covariance Matérn 3/2 plus a nugget,

.. math::

    C(\delta) = (1 - \nu)\Big(1 + \frac{\sqrt3\, \delta}{\ell}\Big)
    e^{-\sqrt3\, \delta/\ell} + \nu\, \mathbb 1[\delta = 0],

with :math:`\nu` = `NUGGET` and the range :math:`\ell` = ``spatial_range`` in
units of :math:`\sqrt{\text{country area}}` (D-096). Two distinct postcodes
at distance :math:`\ell` have correlation 0.435, and 0.126 at :math:`2\ell`.
The nugget is the unstructured postcode part (the iid part of the BYM models
of actuarial spatial work), and it carries the positive definiteness of the
embedding below.

Exact sampling by circulant embedding
-------------------------------------
The field lives on a torus with one side per axis (`torus_sides`):
:math:`M_e = \operatorname{fast\_len}(\max(2(K_e - 1), K_e + P))`, :math:`P
= \lceil 8 \ell \sqrt n \rceil`, :math:`K_e` the extent of the country along
axis :math:`e` and `fast_len` the smallest :math:`2^i 3^j 5^k` not below its
argument. The covariance table :math:`c[i, j] = C(h \sqrt{\delta_a(i)^2 +
\delta_b(j)^2})`, with the wrapped offsets :math:`\delta(i) = \min(i, M -
i)` and exact integer squares, has the eigenvalues :math:`\Lambda =
\operatorname{Re}\,\texttt{rfft2}(c)` (`torus_eigenvalues`). A world whose
smallest eigenvalue is below :math:`\nu/4` is refused with `WorldError`; it
is about 0.075 at worst over the valid knobs. The field is

.. math::

    Y = \texttt{irfft2}\big(\sqrt\Lambda \odot \texttt{rfft2}(W)\big),
    \qquad g_p = Y[a_p - \min a,\ b_p - \min b],

with :math:`W` one ``standard_normal((M_a, M_b))`` draw from the world stream
``spatial/field`` (``sev_spatial/field`` for the severity); the first index
runs along the ``col`` axis. Since :math:`M_e \ge 2(K_e - 1)`, every offset
between two postcodes is its own wrapped offset, so the torus covariance
restricted to the country is exactly :math:`[C(\lVert x_p - x_q \rVert)]`,
and :math:`W \mapsto Y` is its symmetric square root: :math:`g` has exactly
the target covariance up to rounding. No factorisation is involved; the
nugget bounds the amplification of rounding errors (:math:`\Lambda \ge
\nu/4`), so the field differs between FFT implementations by about
:math:`10^{-13}` at most.

The component
-------------
On the reference sample ``R``:

.. math::

    \bar g_r = \operatorname{mean}_{i \in R,\ r(i) = r} g_{p(i)},
    \qquad
    \varrho_p = g_p - \bar g_{r(p)},
    \qquad
    z_\text{pc}(x) = \frac{\varrho_{p(x)} - \operatorname{mean}_R \varrho}
                          {\operatorname{sd}_R \varrho}.

:math:`z_\text{pc}` is a function of the postcode alone, with mean 0 and
standard deviation 1 on ``R``, and exactly orthogonal there to every function
of the region (the D-063 analogue: the region is a function of the
postcode). The values :math:`g` are stored in the card, so
`PostcodeComponent.from_dict` never redraws them and recomputes
:math:`z_\text{pc}` with the same operations, bit for bit. The severity uses
an independent field from ``sev_spatial/field`` with the same family, range,
nugget and torus (D-108).
"""

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike

from insbench.components._features import FeatureView, Reference
from insbench.components._numerics import (
    FloatArray,
    IntArray,
    WorldError,
    check_target,
    frozen,
    moments,
    residual_scale,
    spread,
    stream_root,
)
from insbench.geography import REGIONS, check_n_postcodes, geometry, postcode_codes
from insbench.rng import world_stream

__all__ = [
    "COLUMN",
    "FAMILY",
    "MIN_EIGENVALUE",
    "NUGGET",
    "PADDING",
    "SPATIAL_RANGE",
    "PostcodeComponent",
    "SpatialField",
    "build_postcode",
    "check_spatial_range",
    "covariance",
    "fast_len",
    "spatial_field",
    "standardise_field",
    "torus_covariance",
    "torus_eigenvalues",
    "torus_sides",
]

COLUMN: Final[str] = "postcode"
"""The column of ``X`` that the component reads."""

FAMILY: Final[str] = "matern32"
"""Covariance family of the field: Matérn with smoothness 3/2 *(prov.)*."""

NUGGET: Final[float] = 0.1
r"""The nugget :math:`\nu` *(prov.)*: the share of the field's variance that is iid."""

MIN_EIGENVALUE: Final[float] = NUGGET / 4.0
r"""Smallest accepted eigenvalue of the torus covariance, :math:`\nu / 4`."""

PADDING: Final[float] = 8.0
r"""Padding of the torus in ranges: :math:`P = \lceil 8 \ell \sqrt n \rceil` cells."""

SPATIAL_RANGE: Final[tuple[float, float]] = (0.02, 0.5)
"""Valid values of ``spatial_range`` (closed interval; spec §12.1)."""

_SQRT3: Final[float] = math.sqrt(3.0)
_STREAM: Final[str] = "field"
_KEYS: Final[tuple[str, ...]] = (
    "target",
    "family",
    "spatial_range",
    "nugget",
    "n_postcodes",
    "spacing",
    "torus",
    "min_eigenvalue",
    "field",
    "region_means",
    "mean",
    "sd",
)


def _real(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"postcode: {what} must be a number, got {type(value).__name__}")
    return float(value)


def _reals(values: object, what: str) -> list[float]:
    if not isinstance(values, list | tuple):
        raise TypeError(f"postcode: {what} must be a list of numbers, got {type(values).__name__}")
    return [_real(value, what) for value in values]  # a loop over postcodes or regions


# --- validation ----------------------------------------------------------------------


def check_spatial_range(value: object) -> float:
    r"""Validate ``spatial_range`` and return it as a Python ``float``.

    Parameters
    ----------
    value : object
        A real number in `SPATIAL_RANGE`; ``bool`` is rejected.

    Returns
    -------
    float
        The range :math:`\ell` in units of the square root of the country area.

    Raises
    ------
    TypeError
        If `value` is not a real number.
    ValueError
        If `value` is not finite or outside ``[0.02, 0.5]``.

    Examples
    --------
    >>> from insbench.components.spatial import check_spatial_range
    >>> check_spatial_range(0.15)
    0.15
    """
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(
            f"spatial_range must be a real number, got {value!r} ({type(value).__name__})"
        )
    number = float(value)
    low, high = SPATIAL_RANGE
    if not low <= number <= high:  # also rejects NaN
        raise ValueError(f"spatial_range must be in [{low:g}, {high:g}], got {value!r}")
    return number


# --- covariance and torus ------------------------------------------------------------


def covariance(distance: ArrayLike, spatial_range: float) -> FloatArray:
    r"""Evaluate the covariance :math:`C(\delta)` of the field (Matérn 3/2 plus nugget).

    Parameters
    ----------
    distance : array-like
        Non-negative distances in units of the square root of the country
        area.
    spatial_range : float
        The range :math:`\ell`, in `SPATIAL_RANGE`.

    Returns
    -------
    numpy.ndarray
        float64 :math:`(1 - \nu)(1 + u) e^{-u}` with :math:`u = \sqrt3\,
        \delta / \ell`, plus :math:`\nu` where the distance is exactly 0, so
        :math:`C(0) = 1`.

    Raises
    ------
    ValueError
        If a distance is negative or not finite, or `spatial_range` is
        invalid.

    Examples
    --------
    >>> from insbench.components.spatial import covariance
    >>> covariance([0.0, 0.15, 0.30], 0.15).round(3).tolist()  # at 0, l and 2 l
    [1.0, 0.435, 0.126]
    """
    ell = check_spatial_range(spatial_range)
    delta = np.asarray(distance, dtype=np.float64)
    if not (np.isfinite(delta).all() and (delta >= 0.0).all()):
        raise ValueError("distances must be finite and non-negative")
    scaled = _SQRT3 * delta / ell
    out = np.asarray((1.0 - NUGGET) * (1.0 + scaled) * np.exp(-scaled), dtype=np.float64)
    out[delta == 0.0] += NUGGET
    return out


def fast_len(size: int) -> int:
    """Return the smallest integer of the form ``2**i * 3**j * 5**k`` not below `size`.

    Parameters
    ----------
    size : int
        At least 1.

    Returns
    -------
    int
        Found by an integer search, so it is the same on every platform.

    Examples
    --------
    >>> from insbench.components.spatial import fast_len
    >>> fast_len(105), fast_len(363), fast_len(1)
    (108, 375, 1)
    """
    if isinstance(size, bool) or not isinstance(size, int | np.integer) or size < 1:
        raise ValueError(f"size must be a positive integer, got {size!r}")
    candidate = int(size)
    while True:
        rest = candidate
        for factor in (2, 3, 5):
            while rest % factor == 0:
                rest //= factor
        if rest == 1:
            return candidate
        candidate += 1


def torus_sides(n_postcodes: int, spatial_range: float) -> tuple[int, int]:
    r"""Return the sides :math:`(M_a, M_b)` of the torus of the field (spec §12.5).

    :math:`M_e = \operatorname{fast\_len}(\max(2(K_e - 1), K_e + P))` for each
    axis, with :math:`K_e` the extent of the country (`Geometry.extent`) and
    :math:`P` = ``math.ceil((8.0 * ell) * math.sqrt(n))``, evaluated in this
    order with correctly rounded operations, so the sides are the same on
    every platform.

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes, 200 to 5000.
    spatial_range : float
        The range :math:`\ell`, in `SPATIAL_RANGE`.

    Returns
    -------
    tuple of int
        :math:`(M_a, M_b)`, along the ``col`` and the ``row`` axis.

    Examples
    --------
    >>> from insbench.components.spatial import torus_sides
    >>> torus_sides(2000, 0.15), torus_sides(5000, 0.5)
    ((108, 108), (375, 375))
    """
    geo = geometry(n_postcodes)
    ell = check_spatial_range(spatial_range)
    padding = math.ceil((PADDING * ell) * math.sqrt(geo.n_postcodes))
    k_a, k_b = geo.extent
    return (
        fast_len(max(2 * (k_a - 1), k_a + padding)),
        fast_len(max(2 * (k_b - 1), k_b + padding)),
    )


@functools.lru_cache(maxsize=8)
def _offset_norms(sides: tuple[int, int]) -> FloatArray:
    r"""``sqrt(delta_a(i)**2 + delta_b(j)**2)`` on the torus, from exact integer squares."""
    first = np.arange(sides[0], dtype=np.int64)
    second = np.arange(sides[1], dtype=np.int64)
    wrapped_a = np.minimum(first, sides[0] - first)
    wrapped_b = np.minimum(second, sides[1] - second)
    squares = wrapped_a[:, None] * wrapped_a[:, None] + wrapped_b[None, :] * wrapped_b[None, :]
    norms = np.asarray(np.sqrt(squares.astype(np.float64)), dtype=np.float64)
    norms.setflags(write=False)
    return norms


def torus_covariance(n_postcodes: int, spatial_range: float) -> FloatArray:
    r"""Return the covariance table :math:`c` of the torus.

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes, 200 to 5000.
    spatial_range : float
        The range :math:`\ell`, in `SPATIAL_RANGE`.

    Returns
    -------
    numpy.ndarray
        float64, shape `torus_sides`: :math:`c[i, j] = C(h \sqrt{\delta_a(i)^2
        + \delta_b(j)^2})` with :math:`h` = `Geometry.spacing` and the wrapped
        offsets :math:`\delta(i) = \min(i, M - i)`; the nugget is only at
        ``[0, 0]``. Row :math:`i` and column :math:`j` are offsets along the
        ``col`` and the ``row`` axis.

    Examples
    --------
    >>> from insbench.components.spatial import torus_covariance
    >>> table = torus_covariance(2000, 0.15)
    >>> table.shape, float(table[0, 0]), round(float(table[1, 0]), 2)  # a neighbour: 0.87
    ((108, 108), 1.0, 0.87)
    """
    sides = torus_sides(n_postcodes, spatial_range)
    distance = geometry(n_postcodes).spacing * _offset_norms(sides)
    return covariance(distance, spatial_range)


def torus_eigenvalues(n_postcodes: int, spatial_range: float) -> FloatArray:
    r"""Return the eigenvalues :math:`\Lambda` of the block-circulant torus covariance.

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes, 200 to 5000.
    spatial_range : float
        The range :math:`\ell`, in `SPATIAL_RANGE`.

    Returns
    -------
    numpy.ndarray
        float64 :math:`\operatorname{Re}\,\texttt{rfft2}(c)` of `torus_covariance`
        (``numpy.fft``, unnormalised forward transform), shape ``(M_a, M_b // 2
        + 1)``. The table is real and even, so these are all the eigenvalues
        (the others are their mirror images). This function does not apply
        the guard; `spatial_field` does.

    Examples
    --------
    >>> from insbench.components.spatial import MIN_EIGENVALUE, torus_eigenvalues
    >>> bool(torus_eigenvalues(2000, 0.15).min() >= MIN_EIGENVALUE)
    True
    """
    table = torus_covariance(n_postcodes, spatial_range)
    return np.ascontiguousarray(np.fft.rfft2(table).real, dtype=np.float64)


# --- the field -----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SpatialField:
    r"""A draw of the random field on the postcodes.

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes.
    spatial_range : float
        The range :math:`\ell`.
    values : numpy.ndarray
        The field :math:`g`, one value per postcode in label order
        (read-only).
    torus : tuple of int
        :math:`(M_a, M_b)`.
    min_eigenvalue : float
        The smallest eigenvalue of the torus covariance.
    """

    n_postcodes: int
    spatial_range: float
    values: FloatArray
    torus: tuple[int, int]
    min_eigenvalue: float


def spatial_field(
    dgp_seed: int, n_postcodes: int, spatial_range: float, *, target: str = "frequency"
) -> SpatialField:
    r"""Draw the random field of a world on its postcodes (spec §12.5, "Draw").

    Parameters
    ----------
    dgp_seed : int
        World seed, in ``[0, 2**128)``.
    n_postcodes : int
        Number of postcodes, 200 to 5000.
    spatial_range : float
        The range :math:`\ell`, in `SPATIAL_RANGE`.
    target : str, default "frequency"
        ``"frequency"`` draws from the world stream ``spatial/field``,
        ``"severity"`` from ``sev_spatial/field``; one
        ``standard_normal((M_a, M_b))`` draw each.

    Returns
    -------
    SpatialField
        :math:`g_p = Y[a_p - \min a,\ b_p - \min b]` with :math:`Y =
        \texttt{irfft2}(\sqrt\Lambda \odot \texttt{rfft2}(W), s=(M_a, M_b))`;
        each value has variance 1. It depends only on `dgp_seed`,
        `n_postcodes`, `spatial_range` and `target`.

    Raises
    ------
    WorldError
        If the smallest eigenvalue of the torus covariance is below
        `MIN_EIGENVALUE` (it is about 0.075 at worst over the valid
        arguments).

    Examples
    --------
    >>> from insbench.components.spatial import spatial_field
    >>> g = spatial_field(0, 2000, 0.15)
    >>> g.values.shape, g.torus
    ((2000,), (108, 108))
    >>> bool((g.values == spatial_field(0, 2000, 0.15).values).all())
    True
    """
    geo = geometry(n_postcodes)
    ell = check_spatial_range(spatial_range)
    # The drift world shares this component (spec §12.8): only the two targets are valid.
    root = stream_root("spatial", check_target(target))
    sides = torus_sides(geo.n_postcodes, ell)
    eigenvalues = torus_eigenvalues(geo.n_postcodes, ell)
    smallest = float(np.min(eigenvalues))
    if not smallest >= MIN_EIGENVALUE:
        raise WorldError(
            f"the covariance of the spatial field is not safely positive definite on its "
            f"{sides[0]} x {sides[1]} torus: smallest eigenvalue {smallest!r} below "
            f"{MIN_EIGENVALUE!r} (n_postcodes = {geo.n_postcodes}, spatial_range = {ell!r}). "
            "Please report it with the knobs."
        )
    noise = world_stream(dgp_seed, root, _STREAM).standard_normal(sides)
    surface = np.fft.irfft2(np.sqrt(eigenvalues) * np.fft.rfft2(noise), s=sides)
    low_a, low_b = geo.origin
    values = surface[geo.col - low_a, geo.row - low_b]
    return SpatialField(
        n_postcodes=geo.n_postcodes,
        spatial_range=ell,
        values=frozen(values),
        torus=sides,
        min_eigenvalue=smallest,
    )


# --- the component -------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PostcodeComponent:
    r"""The ``postcode`` component of a world (frequency or severity).

    Parameters
    ----------
    n_postcodes : int
        Number of postcodes, 200 to 5000; it fixes the geometry and the labels.
    spatial_range : float
        The range :math:`\ell` of the field, in `SPATIAL_RANGE`.
    torus : tuple of int
        :math:`(M_a, M_b)`; must equal `torus_sides` of the two above.
    min_eigenvalue : float
        Smallest eigenvalue of the torus covariance (diagnostic), at least
        `MIN_EIGENVALUE`.
    field : array-like
        The field :math:`g`, one finite value per postcode in label order.
    region_means : array-like
        :math:`\bar g_r` for the 20 regions.
    mean, sd : float
        Mean and standard deviation of :math:`\varrho` on the reference sample.
    target : str, default "frequency"
        ``"frequency"`` or ``"severity"``; only the stream of the field
        differs.

    Attributes
    ----------
    values : numpy.ndarray
        :math:`z_\text{pc}` of every postcode in label order (read-only),
        computed from the parameters.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a parameter is invalid or the torus does not match the number of
        postcodes and the range.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components import Reference
    >>> from insbench.components.spatial import PostcodeComponent, build_postcode
    >>> from insbench.geography import postcode_categorical, reference_postcodes
    >>> from insbench.portfolio import category_codes
    >>> from insbench.rng import world_stream
    >>> from insbench.world import reference_sample
    >>> X, exposure = reference_sample(7, n_ref=5_000)
    >>> latent = world_stream(7, "ref", "density").standard_normal(5_000)  # Z of the density
    >>> codes = reference_postcodes(7, category_codes("region", X["region"]), latent, 200)
    >>> X["postcode"] = postcode_categorical(codes, 200)
    >>> reference = Reference(X, exposure)
    >>> component = build_postcode(7, reference, n_postcodes=200, spatial_range=0.15)
    >>> z = component(reference.view)
    >>> bool(abs(z.mean()) < 1e-12), bool(abs(z.std() - 1.0) < 1e-12)
    (True, True)
    >>> PostcodeComponent.from_dict(component.to_dict()) == component
    True
    """

    n_postcodes: int
    spatial_range: float
    torus: tuple[int, int]
    min_eigenvalue: float
    field: FloatArray
    region_means: FloatArray
    mean: float
    sd: float
    target: str = "frequency"
    values: FloatArray = dataclass_field(init=False, repr=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "target", check_target(self.target))
        geo = geometry(self.n_postcodes)
        put(self, "n_postcodes", geo.n_postcodes)
        put(self, "spatial_range", check_spatial_range(self.spatial_range))
        torus = tuple(self.torus)
        if any(isinstance(side, bool) or not isinstance(side, int | np.integer) for side in torus):
            raise TypeError(f"postcode: torus must hold integers, got {self.torus!r}")
        if len(torus) != 2:
            raise ValueError(f"postcode: torus must hold two sides, got {self.torus!r}")
        sides = torus_sides(geo.n_postcodes, self.spatial_range)
        if (int(torus[0]), int(torus[1])) != sides:
            raise ValueError(
                f"postcode: torus {list(torus)} does not match n_postcodes = {geo.n_postcodes} "
                f"and spatial_range = {self.spatial_range!r}, which give {list(sides)}"
            )
        put(self, "torus", sides)
        put(self, "min_eigenvalue", float(self.min_eigenvalue))
        if not (math.isfinite(self.min_eigenvalue) and self.min_eigenvalue >= MIN_EIGENVALUE):
            raise ValueError(
                f"postcode: min_eigenvalue must be finite and at least {MIN_EIGENVALUE!r}, "
                f"got {self.min_eigenvalue!r}"
            )
        for name, size in (("field", geo.n_postcodes), ("region_means", len(REGIONS))):
            values = frozen(getattr(self, name))
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"postcode: {name} must hold {size} finite numbers")
            put(self, name, values)
        put(self, "mean", float(self.mean))
        put(self, "sd", float(self.sd))
        if not (math.isfinite(self.mean) and math.isfinite(self.sd) and self.sd > 0.0):
            raise ValueError("postcode: mean must be finite and sd positive")
        put(self, "values", frozen((self._centred() - self.mean) / self.sd))

    def _centred(self) -> FloatArray:
        r""":math:`\varrho_p = g_p - \bar g_{r(p)}` of every postcode."""
        return np.asarray(
            self.field - self.region_means[geometry(self.n_postcodes).region], dtype=np.float64
        )

    def evaluate(self, codes: ArrayLike) -> FloatArray:
        r"""Evaluate :math:`z_\text{pc}` at postcode codes.

        Parameters
        ----------
        codes : array-like
            Integer codes from 0 to ``n_postcodes - 1`` (positions in the
            label list; `insbench.geography.postcode_codes`).

        Returns
        -------
        numpy.ndarray
            float64, one value per code.

        Raises
        ------
        ValueError
            If a code is not an integer in range.
        """
        positions = np.asarray(codes)
        if positions.ndim != 1 or (positions.size and positions.dtype.kind not in "iu"):
            raise ValueError("postcode codes must be a one-dimensional array of integers")
        if positions.size and (
            int(np.min(positions)) < 0 or int(np.max(positions)) >= self.n_postcodes
        ):
            raise ValueError(f"postcode codes must lie in [0, {self.n_postcodes - 1}]")
        return np.asarray(self.values[positions], dtype=np.float64)

    def codes(self, view: FeatureView) -> IntArray:
        """Return the validated postcode codes of the policies of `view`.

        Raises
        ------
        ValueError
            If ``X`` has no ``postcode`` column, several of them, or a value
            that is not a label of `n_postcodes`.
        """
        frame = view.frame
        if COLUMN not in frame.columns:
            raise ValueError(f"X lacks the columns {[COLUMN]} needed by the truth")
        column: Any = frame[COLUMN]
        if getattr(column, "ndim", 1) != 1:
            raise ValueError(f"X must have exactly one column named {COLUMN!r}")
        return postcode_codes(column, self.n_postcodes)

    def __call__(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`z_\text{pc}` for the policies of `view`.

        Only the ``postcode`` column is read; the value depends on the
        postcode alone, whatever the policy's ``region`` says (spec §12.5).
        """
        return np.asarray(self.values[self.codes(view)], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`).

        Returns
        -------
        dict
            The card block of spec §12.5, in this order: ``target``,
            ``family`` (`FAMILY`), ``spatial_range``, ``nugget`` (`NUGGET`),
            ``n_postcodes``, ``spacing`` (:math:`h`), ``torus``
            (:math:`[M_a, M_b]`), ``min_eigenvalue``, ``field`` (:math:`g`,
            one float per postcode in label order), ``region_means`` (20
            floats), ``mean`` and ``sd``.
        """
        return {
            "target": self.target,
            "family": FAMILY,
            "spatial_range": self.spatial_range,
            "nugget": NUGGET,
            "n_postcodes": self.n_postcodes,
            "spacing": geometry(self.n_postcodes).spacing,
            "torus": list(self.torus),
            "min_eigenvalue": self.min_eigenvalue,
            "field": self.field.tolist(),
            "region_means": self.region_means.tolist(),
            "mean": self.mean,
            "sd": self.sd,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        n_postcodes: int | None = None,
        spatial_range: float | None = None,
    ) -> "PostcodeComponent":
        """Rebuild the component from `to_dict` output, without drawing anything.

        Parameters
        ----------
        data : mapping
            Output of `to_dict`, possibly after a JSON round trip: exactly its
            keys, with numbers as Python ints and floats.
        n_postcodes : int, optional
            The world's knob. If given, the description must be for this
            number of postcodes.
        spatial_range : float, optional
            The world's knob. If given, the description must have this range.

        Returns
        -------
        PostcodeComponent
            Whose `values` are recomputed from ``field`` with the operations of
            `standardise_field`, so they are bit-identical to the original's.

        Raises
        ------
        TypeError
            If `data` is not a mapping or a value has the wrong type.
        ValueError
            If a key is missing or unknown, the family, the nugget or the
            spacing is not that of this version, the description does not match
            `n_postcodes` or `spatial_range`, or a value is invalid (see the
            class).
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"a postcode description must be a mapping, got {type(data).__name__}")
        missing = [key for key in _KEYS if key not in data]
        unknown = sorted(str(key) for key in data if key not in _KEYS)
        if missing or unknown:
            raise ValueError(
                f"postcode: a description has the keys {list(_KEYS)}; "
                f"missing {missing}, unknown {unknown}"
            )
        if data["family"] != FAMILY or _real(data["nugget"], "nugget") != NUGGET:
            raise ValueError(
                f"postcode: the description uses the family {data['family']!r} with nugget "
                f"{data['nugget']!r}; this version of insbench uses {FAMILY!r} with {NUGGET!r}"
            )
        size = data["n_postcodes"]
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"postcode: n_postcodes must be an int, got {type(size).__name__}")
        if n_postcodes is not None and size != n_postcodes:
            raise ValueError(
                f"postcode: the description is for n_postcodes = {size}, "
                f"the knobs have {n_postcodes}"
            )
        ell = _real(data["spatial_range"], "spatial_range")
        if spatial_range is not None and ell != spatial_range:
            raise ValueError(
                f"postcode: the description has spatial_range = {ell!r}, "
                f"the knobs have {spatial_range!r}"
            )
        torus = data["torus"]
        if not isinstance(torus, list | tuple):
            raise TypeError(f"postcode: torus must be a list, got {type(torus).__name__}")
        component = cls(
            n_postcodes=size,
            spatial_range=ell,
            torus=tuple(torus),
            min_eigenvalue=_real(data["min_eigenvalue"], "min_eigenvalue"),
            field=frozen(_reals(data["field"], "field")),
            region_means=frozen(_reals(data["region_means"], "region_means")),
            mean=_real(data["mean"], "mean"),
            sd=_real(data["sd"], "sd"),
            target=data["target"],
        )
        if _real(data["spacing"], "spacing") != geometry(size).spacing:
            raise ValueError(
                f"postcode: the description has spacing {data['spacing']!r}, which is not "
                f"1 / sqrt({size})"
            )
        return component

    def __eq__(self, other: object) -> bool:
        """Two components are equal if their descriptions are equal."""
        if not isinstance(other, PostcodeComponent):
            return NotImplemented
        return self.to_dict() == other.to_dict()


def standardise_field(
    spatial: SpatialField, reference_codes: ArrayLike, *, target: str = "frequency"
) -> PostcodeComponent:
    r"""Residualise a field on the region and standardise it on the reference sample.

    Parameters
    ----------
    spatial : SpatialField
        The field, from `spatial_field`.
    reference_codes : array-like
        The postcode codes of the policies of ``R`` (`insbench.geography.postcode_codes`).
        Their regions are those of the geometry, which are the policies'
        regions: ``R`` draws its postcodes within its regions.
    target : str, default "frequency"
        ``"frequency"`` or ``"severity"``.

    Returns
    -------
    PostcodeComponent
        With the policy-weighted region means :math:`\bar g_r` (``bincount``),
        and the mean and standard deviation of :math:`\varrho` over ``R``.

    Raises
    ------
    ValueError
        If a code is invalid.
    WorldError
        If a region has no policy in ``R``, the standard deviation of
        :math:`\varrho` on ``R`` is at most ``1e-4``, or :math:`\varrho`
        keeps no more than ``1e-6`` of the variance of :math:`g` on ``R``
        (the nugget alone keeps about 0.1).
    """
    if not isinstance(spatial, SpatialField):
        raise TypeError(f"spatial must be a SpatialField, got {type(spatial).__name__}")
    geo = geometry(spatial.n_postcodes)
    codes = np.asarray(reference_codes)
    if codes.ndim != 1 or (codes.size and codes.dtype.kind not in "iu"):
        raise ValueError("reference_codes must be a one-dimensional array of integers")
    if codes.size and (int(np.min(codes)) < 0 or int(np.max(codes)) >= geo.n_postcodes):
        raise ValueError(f"reference_codes must lie in [0, {geo.n_postcodes - 1}]")
    region = geo.region[codes]
    counts = np.bincount(region, minlength=len(REGIONS))
    if int(np.min(counts)) == 0:
        missing = REGIONS[int(np.argmin(counts))]
        raise WorldError(
            f"the reference sample of {codes.size} policies has no policy in region "
            f"{missing!r}; it is too small to define the postcode component"
        )
    on_reference = spatial.values[codes]
    sums = np.bincount(region, weights=on_reference, minlength=len(REGIONS))
    region_means = sums / counts
    centred = spatial.values - region_means[geo.region]
    centred_reference = centred[codes]
    what = f"the postcode field of the {target}, residualised on the region"
    mean, sd = spread(centred_reference, scale=1.0, what=what)
    residual_scale(centred_reference, moments(on_reference)[1], what=what)
    return PostcodeComponent(
        n_postcodes=spatial.n_postcodes,
        spatial_range=spatial.spatial_range,
        torus=spatial.torus,
        min_eigenvalue=spatial.min_eigenvalue,
        field=spatial.values,
        region_means=region_means,
        mean=mean,
        sd=sd,
        target=target,
    )


def build_postcode(
    dgp_seed: int,
    reference: Reference,
    *,
    n_postcodes: int,
    spatial_range: float,
    target: str = "frequency",
) -> PostcodeComponent:
    """Draw the ``postcode`` component of a world and standardise it on the reference sample.

    Parameters
    ----------
    dgp_seed : int
        World seed; the stream ``spatial/field`` is used for the frequency,
        ``sev_spatial/field`` for the severity.
    reference : Reference
        The reference sample; its frame must hold the ``postcode`` column
        (drawn by `insbench.geography.reference_postcodes`).
    n_postcodes : int
        The knob ``n_postcodes``, 200 to 5000.
    spatial_range : float
        The knob ``spatial_range``, in `SPATIAL_RANGE`.
    target : str, default "frequency"
        ``"frequency"`` or ``"severity"``.

    Returns
    -------
    PostcodeComponent
        With mean 0 and standard deviation 1 on the reference sample, and
        exactly orthogonal there to every function of the region.

    Raises
    ------
    TypeError
        If `reference` is not a `Reference` or a knob has the wrong type.
    ValueError
        If a knob is invalid or the ``postcode`` column of the reference
        sample is missing or invalid.
    WorldError
        As for `spatial_field` and `standardise_field`.

    See Also
    --------
    PostcodeComponent : An example.
    """
    if not isinstance(reference, Reference):
        raise TypeError(
            f"reference must be an insbench.components.Reference, got {type(reference).__name__}"
        )
    target = check_target(target)
    n = check_n_postcodes(n_postcodes)
    ell = check_spatial_range(spatial_range)
    frame = reference.view.frame
    if COLUMN not in frame.columns:
        raise ValueError(f"the reference sample lacks the column {COLUMN!r}")
    codes = postcode_codes(frame[COLUMN], n)
    return standardise_field(spatial_field(dgp_seed, n, ell, target=target), codes, target=target)
