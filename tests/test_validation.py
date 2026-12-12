"""Check the physical references used in the validation figures."""

import numpy as np
from astropy.table import Table

from smpy.snr import generate_multiple_shear_dfs
from validation.accuracy import null_catalog

def test_null_catalog_and_first_shuffle_use_different_rotations():
    """Repeating the null rotation would square its complex phase."""
    table = Table(dict(g1_Rinv=np.full(32, 0.1), g2_Rinv=np.zeros(32)))
    rotated, seed = null_catalog(table, 0)
    shear = rotated.to_pandas().rename(columns={"g1_Rinv": "g1", "g2_Rinv": "g2"})
    first = next(generate_multiple_shear_dfs(shear, num_shuffles=1, seed=seed))
    phase = (shear["g1"] + 1j * shear["g2"]) / 0.1
    np.testing.assert_allclose(np.abs(phase), 1)
    assert not np.allclose(first["g1"] + 1j * first["g2"], 0.1 * phase**2)
