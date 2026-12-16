"""Golden snapshots of the vehicle-model catalogue (spec §12.4, §12.11).

The catalogue is a pure function of ``n_vehicle_models``, the same in every world
(D-020): the labels (brand-major, then rank) and the models per brand are exact
columns. They pin the allocation (Webster with at least two models per brand) and
the category list of the ``vehicle_model`` column.
"""

import numpy as np
import pytest

from insbench.portfolio import vehicle_model_catalogue


@pytest.mark.parametrize("n_vehicle_models", [24, 400, 2000])
def test_vehicle_model_catalogue(golden, n_vehicle_models):
    catalogue = vehicle_model_catalogue(n_vehicle_models)
    golden(
        f"vehicle_models_n{n_vehicle_models}",
        {
            "labels": np.array(catalogue.labels),
            "models_per_brand": np.array(catalogue.models_per_brand, dtype=np.int64),
        },
    )
