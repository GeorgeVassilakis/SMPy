"""Behavior tests for the Python API."""

import importlib.util
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import MaskedColumn, Table

import smpy
from smpy import Config
from smpy.cli import main
from smpy.mapping_methods import METHODS

CATALOG = Path(__file__).resolve().parents[1] / "examples" / "data" / "forecast_lum_annular.fits"
COLUMNS = dict(g1_col="g1_Rinv", g2_col="g2_Rinv", weight_col="weight")
RADEC = dict(pixel_scale=0.4, **COLUMNS)
PIXEL = dict(coord_system="pixel", downsample_factor=170, coord1_col="X_IMAGE_se", coord2_col="Y_IMAGE_se",
             **COLUMNS)

@pytest.fixture
def table():
    """The example catalog as an astropy Table."""
    return Table.read(CATALOG, hdu=1)

def test_file_and_table_inputs_agree(table):
    """A file path and the same catalog as a Table give identical maps."""
    from_file = smpy.map_mass(CATALOG, **RADEC)
    from_table = smpy.map_mass(table, **RADEC)
    for mode in "EB":
        np.testing.assert_array_equal(from_file.maps[mode], from_table.maps[mode])

def test_grid_reproduces_maps():
    """The grid on a result is the one its maps were made from."""
    result = smpy.map_mass(CATALOG, **RADEC)
    mapper = METHODS["kaiser_squires"](**result.settings["methods"]["kaiser_squires"])
    for mode, grid_map in zip("EB", mapper.create_maps(result.grid)):
        np.testing.assert_array_equal(grid_map, result.maps[mode])

@pytest.mark.parametrize("shuffle_type", ["spatial", "orientation"])
def test_map_mass_has_no_side_effects(table, tmp_path, monkeypatch, shuffle_type):
    """map_mass writes no files and leaves its input and global RNGs alone."""
    monkeypatch.chdir(tmp_path)
    before = table.copy()
    python_state, numpy_state = random.getstate(), np.random.get_state()
    smpy.map_mass(table, create_snr=True, snr={"shuffle_type": shuffle_type, "num_shuffles": 2}, **RADEC)

    assert list(tmp_path.iterdir()) == []
    for name in table.colnames:
        np.testing.assert_array_equal(table[name], before[name])
    after = np.random.get_state()
    assert random.getstate() == python_state
    assert np.array_equal(after[1], numpy_state[1]) and after[2:] == numpy_state[2:]

def test_smpy_command_matches_map_mass(tmp_path):
    """The smpy command and map_mass give the same maps from settings of the
    same names, and the settings record the command writes repeats its run."""
    config_path = tmp_path / "run.yaml"
    config_path.write_text(
        f"general:\n  input_path: {CATALOG}\n  output_directory: out\n  mode: [E, B]\n"
        "  save_plots: false\n  save_fits: true\n  radec: {pixel_scale: 0.4}\n"
        "  g1_col: g1_Rinv\n  g2_col: g2_Rinv\n  weight_col: weight\n"
        "methods:\n  kaiser_squires: {smoothing: 1.5}\n")
    main(["-c", str(config_path)])
    from_python = smpy.map_mass(CATALOG, smoothing=1.5, **RADEC)

    output = tmp_path / "out" / "kaiser_squires"
    for mode in "EB":
        written = fits.getdata(output / f"smpy_output_kaiser_squires_{mode.lower()}_mode.fits")
        np.testing.assert_array_equal(written, from_python.maps[mode])
    record = Config.from_file(output / "smpy_output_kaiser_squires_settings.yaml").resolved()
    assert record == Config.from_file(config_path).resolved()
    assert record["methods"] == from_python.settings["methods"]

def test_numpy_numbers_and_paths_in_settings_save(tmp_path):
    """Settings given from Python as numpy numbers and paths save to YAML
    over an existing file and reload unchanged."""
    config = Config.from_defaults("kaiser_squires", input_path=CATALOG, pixel_scale=np.float64(0.4),
                                  **COLUMNS)
    path = tmp_path / "run.yaml"
    path.write_text("general: {}\n")
    config.save(path)
    assert Config.from_file(path).resolved() == config.resolved()

INVALID = {
    "other method's setting": ({"inpainting_iterations": 5, **RADEC},
                               "Unknown setting 'inpainting_iterations'"),
    "unknown method": ({"method": "kaiser_squirez", **RADEC}, "general.method must be one of"),
    "unknown backend": ({"backend": "other", **RADEC}, "general.backend must be one of numpy, jax"),
    "missing pixel_scale": (COLUMNS, "general.radec.pixel_scale is required"),
    "negative smoothing": ({"smoothing": -1.0, **RADEC}, "smoothing must be a number of at least 0"),
    "unknown filter": ({"method": "aperture_mass", "filter_type": "gauss", **RADEC}, "filter_type must be"),
    "misspelled YAML key": ("plotting:\n  cmapp: magma\n", "Unknown setting 'plotting.cmapp'"),
    "invalid YAML value": ("general:\n  radec: {pixel_scale: 0.4}\n  mode: [E, C]\n",
                           "general.mode may contain only"),
    "misspelled keyword set to None": ({"smoothng": None, **RADEC}, "Unknown setting 'smoothng'"),
    "no reduced-shear step": ({"method": "ks_plus", "reduced_shear_iterations": 0, **RADEC},
                              "reduced_shear_iterations must be an integer of at least 1"),
    "no inpainting": ({"method": "ks_plus", "inpainting_iterations": 0, **RADEC},
                      "inpainting_iterations must be an integer of at least 1"),
    "one starlet scale": ({"method": "ks_plus", "nscales": 1, **RADEC}, "nscales must be null or an integer"),
    "unknown scaling": ("general:\n  radec: {pixel_scale: 0.4}\nplotting:\n  scaling: {type: logg}\n",
                        "plotting.scaling.type must be one of"),
    "scaling as a string": ("general:\n  radec: {pixel_scale: 0.4}\nplotting:\n  scaling: symlog\n",
                            "plotting.scaling must be a mapping"),
}

@pytest.mark.parametrize("settings, name", INVALID.values(), ids=INVALID.keys())
def test_invalid_settings_name_the_setting(settings, name, tmp_path):
    """Invalid keywords and YAML settings raise errors that name them."""
    with pytest.raises(ValueError, match=name):
        if isinstance(settings, str):
            (tmp_path / "run.yaml").write_text(settings)
            smpy.run(tmp_path / "run.yaml")
        else:
            smpy.map_mass(CATALOG, **settings)

@pytest.mark.skipif(importlib.util.find_spec("jax") is not None, reason="requires an environment without JAX")
def test_missing_jax_names_extra_before_reading_catalog(tmp_path):
    """Selecting JAX without the extra fails before opening the catalog."""
    with pytest.raises(ImportError, match=r'pip install "smpy-lensing\[jax\]"'):
        smpy.map_mass(tmp_path / "missing.fits", backend="jax", pixel_scale=0.4)

def nan_shear(table):
    """Set one shear to NaN."""
    table["g1_Rinv"][0] = np.nan

def masked_shear(table):
    """Mask one shear."""
    table["g2_Rinv"] = MaskedColumn(table["g2_Rinv"], mask=np.arange(len(table)) == 0)

def negative_weight(table):
    """Make two galaxies in one pixel cancel each other's weight."""
    for column in ("ra", "dec"):
        table[column][1] = table[column][0]
    table["weight"][1] = -table["weight"][0]

def galaxy_at_antipode(table):
    """Move the last galaxy to the point of the sky opposite the first."""
    table["ra"][-1], table["dec"][-1] = (table["ra"][0] + 180) % 360, -table["dec"][0]

def pixel_unit_on_ra(table):
    """Declare the RA column in pixels."""
    table["ra"].unit = "pix"

@pytest.mark.parametrize("spoil, error", [
    (nan_shear, "Column 'g1_Rinv' has 1 NaN, infinite or masked values"),
    (masked_shear, "Column 'g2_Rinv' has 1 NaN, infinite or masked values"),
    (negative_weight, "Column 'weight' has 1 negative weight"),
    (galaxy_at_antipode, "90 degrees or more from the field center"),
    (pixel_unit_on_ra, "Column 'ra' has unit 'pix', which is not convertible to deg"),
], ids=["NaN shear", "masked shear", "negative weight", "galaxy at the antipode", "RA in pixels"])
def test_unusable_catalogs_raise(table, spoil, error):
    """Catalogs that cannot be mapped raise errors saying why."""
    spoil(table)
    with pytest.raises(ValueError, match=error):
        smpy.map_mass(table, **RADEC)

def test_coordinates_in_radians_give_the_same_maps(table):
    """RA and Dec declared in radians give the maps of the same catalog in
    degrees."""
    in_degrees = smpy.map_mass(table, **RADEC)
    for name in ("ra", "dec"):
        table[name] = table[name].quantity.to("rad")
    in_radians = smpy.map_mass(table, **RADEC)
    for mode in "EB":
        np.testing.assert_allclose(in_radians.maps[mode], in_degrees.maps[mode], rtol=0, atol=1e-12)

def test_unpadded_ks_plus_requires_opt_in_for_wavelet_constraints():
    """Unpadded KS+ recovers a shear wave across two adjacent gaps.

    For a wave along y, gamma1 = -kappa_E and gamma2 = kappa_B = 0.
    Matching wavelet power in just two pixels can make this map diverge.
    """
    y, x = np.indices((9, 11))
    shear = 0.03 * np.cos(2 * np.pi * y / 9)
    weights = np.ones_like(shear)
    weights[3:5, 4] = 0
    table = Table(dict(x=x.ravel(), y=y.ravel(), g1=shear.ravel(), g2=np.zeros(x.size), w=weights.ravel()))
    settings = dict(coord_system="pixel", coord1_col="x", coord2_col="y", downsample_factor=1,
                    weight_col="w", extension_size=0, smoothing=0, reduced_shear_iterations=1)
    default = smpy.map_mass(table, "ks_plus", **settings)
    np.testing.assert_allclose(default.maps["E"], -shear, rtol=0, atol=1e-10)
    np.testing.assert_allclose(default.maps["B"], 0, atol=1e-10)
    assert default.settings["methods"]["ks_plus"]["use_wavelet_constraints"] is False

    with pytest.warns(UserWarning, match="extension_size=0"):
        enabled = smpy.map_mass(table, "ks_plus", use_wavelet_constraints=True, inpainting_iterations=5,
                                **settings)
    assert enabled.settings["methods"]["ks_plus"]["use_wavelet_constraints"] is True

def test_ks_plus_clips_too_many_scales():
    """KS+ reduces an nscales too large for the map to the largest that fits,
    and warns."""
    # 8 is just above the limit for this map, so an unclipped run stays fast
    settings = dict(inpainting_iterations=2, reduced_shear_iterations=1, **RADEC)
    with pytest.warns(UserWarning, match="nscales=8 was clipped"):
        clipped = smpy.map_mass(CATALOG, "ks_plus", nscales=8, **settings)
    largest = smpy.map_mass(CATALOG, "ks_plus", **settings)
    for mode in "EB":
        np.testing.assert_array_equal(clipped.maps[mode], largest.maps[mode])

@pytest.mark.parametrize("settings", [RADEC, PIXEL], ids=["radec", "pixel"])
def test_plot_draws_on_given_axes(settings):
    """plot draws on the axes it is given and leaves the figure open."""
    result = smpy.map_mass(CATALOG, **settings)
    fig, ax = plt.subplots()
    returned_fig, returned_ax, image = result.plot("E", ax=ax)
    assert returned_fig is fig and returned_ax is ax and image in ax.images
    assert plt.fignum_exists(fig.number)
    plt.close(fig)

def test_percentile_scaling_ignores_undefined_pixels(table):
    """Percentile color limits come from the defined pixels of a map with
    undefined ones: aperture-mass SNR inside a hole wider than the aperture."""
    hole = np.hypot((table["ra"] - np.median(table["ra"])) * np.cos(np.deg2rad(np.median(table["dec"]))),
                    table["dec"] - np.median(table["dec"])) < 0.05
    table["weight"][hole] = 0.0
    result = smpy.map_mass(table, "aperture_mass", filter_scale=3, create_snr=True, snr={"num_shuffles": 5},
                           **RADEC)
    snr = result.snr["E"]
    assert np.isnan(snr).any()
    _, _, image = result.plot("E", snr=True, scaling={"percentile": [1, 99]})
    np.testing.assert_allclose([image.norm.vmin, image.norm.vmax], np.nanpercentile(snr, [1, 99]))
    plt.close(image.figure)

def test_pixel_maps_export_to_fits(tmp_path):
    """Pixel-coordinate maps can be written to FITS."""
    result = smpy.map_mass(CATALOG, **PIXEL)
    result.to_fits(tmp_path / "map.fits")
    np.testing.assert_array_equal(fits.getdata(tmp_path / "map.fits"), result.maps["E"])
