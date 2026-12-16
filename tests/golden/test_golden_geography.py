"""Golden snapshots of the postcode geometry and the spatial field (spec §12.11).

The geometry is a pure function of ``n_postcodes`` and is integer arithmetic
plus a fixed search order, so ``postcode``, ``region``, ``col`` and ``row``
must match bit for bit on every platform; ``x`` and ``y`` are products of
integers with ``1 / sqrt(n)`` and are compared as floats.

The field of ``spatial/field`` depends only on ``n_postcodes``,
``spatial_range`` and ``dgp_seed``. The snapshots hold the torus sides (exact)
and ``exp(g)`` in label order at three settings with ``dgp_seed`` 0: the field
is stored as ``exp(g)`` because a relative tolerance with absolute tolerance 0
fails near 0.
"""

import numpy as np
import pytest

from insbench.components.spatial import spatial_field
from insbench.geography import postcode_table

DGP_SEED = 0


@pytest.mark.parametrize("n_postcodes", [200, 2000, 5000])
def test_geography(golden, n_postcodes):
    table = postcode_table(n_postcodes)
    golden(f"geography_n{n_postcodes}", {name: table[name] for name in table.columns})


@pytest.mark.parametrize(("n_postcodes", "spatial_range"), [(200, 0.02), (2000, 0.15), (5000, 0.5)])
def test_spatial_field(golden, n_postcodes, spatial_range):
    field = spatial_field(DGP_SEED, n_postcodes, spatial_range)
    columns = {
        "torus": np.array(field.torus, dtype=np.int64),
        "exp_field": np.exp(field.values),
    }
    golden(f"spatial_field_n{n_postcodes}_d{DGP_SEED}", columns)
