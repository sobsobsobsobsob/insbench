"""Reserved worlds that tests never draw (D-023, D-090, D-129, D-157, D-179)."""

from hypothesis import strategies as st

RESERVED_SEEDS = (
    range(1000, 1020),
    range(2000, 2020),
    range(3000, 3020),
    range(4000, 4020),
    range(5000, 5020),
    range(10000, 11000),
)
"""The acceptance worlds of v0.1-v0.4, and those reserved for v1.0:
4000-4019 (never built, D-217), the D-071 worlds and the family worlds."""


def not_reserved(seed: int) -> bool:
    """Whether ``seed`` lies outside every reserved range."""
    return not any(seed in worlds for worlds in RESERVED_SEEDS)


DGP_SEEDS = st.integers(0, 2**128 - 1).filter(not_reserved)
"""``dgp_seed`` over its whole range, without the reserved worlds."""
