"""Check the physical references used in the validation figures."""

import numpy as np
from astropy.table import Table

import smpy
from smpy.snr import generate_multiple_shear_dfs
from validation.accuracy import TRUTH_SETTINGS, binned_kappa, null_catalog, truth_catalog

def test_halo_reference_uses_uncapped_magnification_and_scalar_convergence():
    """Keep only usable lensing pairs and leave a mass sheet uniform."""
    table = truth_catalog()
    assert np.all((table["nfw_mu"] > 1) & (table["nfw_mu"] < 25))
    # GalSim NFWHalo.getConvergence at galaxy 21366, source redshift 0.767.
    np.testing.assert_allclose(table["kappa"][table["gal_num"] == 21366], [0.4320142863132146],
                               rtol=0, atol=1e-12)
    result = smpy.map_mass(table, **TRUTH_SETTINGS)
    table["kappa"] = 0.05
    np.testing.assert_allclose(binned_kappa(table, result), 0.05, rtol=0, atol=1e-14)

def test_null_catalog_and_first_shuffle_use_different_rotations():
    """Repeating the null rotation would square its complex phase."""
    table = Table(dict(g1_Rinv=np.full(32, 0.1), g2_Rinv=np.zeros(32)))
    rotated, seed = null_catalog(table, 0)
    shear = rotated.to_pandas().rename(columns={"g1_Rinv": "g1", "g2_Rinv": "g2"})
    first = next(generate_multiple_shear_dfs(shear, num_shuffles=1, seed=seed))
    phase = (shear["g1"] + 1j * shear["g2"]) / 0.1
    np.testing.assert_allclose(np.abs(phase), 1)
    assert not np.allclose(first["g1"] + 1j * first["g2"], 0.1 * phase**2)
