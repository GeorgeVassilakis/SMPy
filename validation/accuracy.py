"""Make the figures and numbers of the validation page of the documentation.

Run from anywhere with ``python validation/accuracy.py``. The figures are
written to ``docs/source/_static/validation/`` and the numbers quoted on the
page are printed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from scipy.ndimage import gaussian_filter
from scipy.stats import norm

import smpy

ROOT = Path(__file__).resolve().parents[1]
TRUTH = ROOT / "examples" / "data" / "forecast_lum_truth.fits"
CLUSTER_REDSHIFT = 0.45
CATALOG = ROOT / "examples" / "data" / "forecast_lum_annular.fits"
OUTPUT = ROOT / "docs" / "source" / "_static" / "validation"
NAMES = {"kaiser_squires": "Kaiser-Squires", "ks_plus": "KS+", "aperture_mass": "Aperture mass"}
TRUTH_SETTINGS = dict(g1_col="sky_g1", g2_col="sky_g2", pixel_scale=0.4)

def truth_catalog():
    """Return background galaxies with unmodified lensing measurements.

    Returns
    -------
    table : `astropy.table.Table`
        Simulation records with convergence and local west/north shear.
        The original shear columns remain in the image frame.

    Notes
    -----
    Two central sources have magnification capped at 25 and one has
    unit magnification and zero shear in place of its strong-lensing
    values. Exclude these from both the maps and the reference.
    """
    table = Table.read(TRUTH, hdu=1)
    mu = table["nfw_mu"]
    table = table[(table["redshift"] > CLUSTER_REDSHIFT) & (mu > 1) & (mu < 25)]
    shear = table["nfw_g1"] + 1j * table["nfw_g2"]
    table["kappa"] = 1 - 1 / np.sqrt(table["nfw_mu"] * (1 - np.abs(shear)**2))

    # Preserve the shear relative to the radius from the simulated halo
    # when changing from the image axes to each source's local sky axes.
    image_angle = np.arctan2(table["y_image"] - 3190.5, table["x_image"] - 4784.5)
    sources = SkyCoord(table["ra"], table["dec"], unit="deg")
    lens = SkyCoord(199.5, 33.1, unit="deg")
    sky_angle = sources.position_angle(lens).rad - np.pi / 2
    local = shear * np.exp(2j * (sky_angle - image_angle))
    table["sky_g1"], table["sky_g2"] = local.real, local.imag
    return table

def binned_kappa(table, result):
    """Average scalar convergence on the map grid, including masked pixels.

    Parameters
    ----------
    table : `astropy.table.Table`
        Full truth catalog used to make the map.
    result : `smpy.MassMap`
        Map providing the pixel boundaries and coordinate system.

    Returns
    -------
    kappa : `numpy.ndarray`
        Mean convergence per pixel, independent of shear weights.
    """
    general = result.settings["general"]
    columns = general[general["coord_system"]]
    x, y = result.wcs.world_to_pixel_values(table[columns["coord1_col"]], table[columns["coord2_col"]])
    ny, nx = result.grid.counts.shape
    edges = ((-0.5, ny - 0.5), (-0.5, nx - 0.5))
    total, _, _ = np.histogram2d(y, x, bins=(ny, nx), range=edges, weights=table["kappa"])
    counts, _, _ = np.histogram2d(y, x, bins=(ny, nx), range=edges)
    if np.any(counts == 0) or not np.array_equal(counts, result.grid.counts):
        raise ValueError("The truth catalog must cover the map and match its pixel counts")
    return total / counts

def show(ax, image, title, **style):
    """Draw a map with north up and east to the left."""
    im = ax.imshow(image, origin="lower", **style)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return im

def truth_recovery(table):
    """Compare each method's E map of the noiseless truth catalog with the
    true convergence, smoothed like the maps.

    Every map is shown and compared after removing its mean, which shear does
    not determine.
    """
    results = {method: smpy.map_mass(table, method, **TRUTH_SETTINGS) for method in NAMES}
    kappa = gaussian_filter(binned_kappa(table, results["kaiser_squires"]), 2.0)
    kappa -= kappa.mean()
    true_peak = np.unravel_index(np.argmax(kappa), kappa.shape)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.2), layout="constrained")
    style = dict(cmap="magma", vmin=kappa.min(), vmax=kappa.max())
    show(axes[0], kappa, "True convergence", **style)
    for ax, (method, result) in zip(axes[1:], results.items()):
        map_e, map_b = result.maps["E"] - result.maps["E"].mean(), result.maps["B"]
        peak = np.unravel_index(np.argmax(map_e), map_e.shape)
        line = (f"{NAMES[method]}: peak offset {np.subtract(peak, true_peak)} pixels, "
                f"B/E spread {np.std(map_b) / np.std(map_e):.3f}")
        if method == "aperture_mass":
            fig.colorbar(show(ax, map_e, NAMES[method], cmap="magma"), ax=ax, label="Aperture mass")
        else:
            im = show(ax, map_e, NAMES[method], **style)
            line += (f", correlation with truth {np.corrcoef(map_e.ravel(), kappa.ravel())[0, 1]:.4f}, "
                     f"RMS error {np.sqrt(np.mean((map_e - kappa) ** 2)):.4f} "
                     f"(true peak {kappa.max():.3f})")
        print(line)
    fig.colorbar(im, ax=axes[:3], label="Convergence")
    fig.savefig(OUTPUT / "truth_recovery.png", dpi=120)
    plt.close(fig)

def holes(table):
    """Compare Kaiser-Squires and KS+ inside holes cut in the truth catalog.

    Galaxies in the holes get zero weight, so the map grid is unchanged.
    Each map is compared after removing its mean over the observed pixels,
    which shear does not determine.
    """
    rng = np.random.default_rng(3)
    table["weight"] = 1.0
    for ra, dec in zip(rng.uniform(table["ra"].min(), table["ra"].max(), 8),
                       rng.uniform(table["dec"].min(), table["dec"].max(), 8)):
        offset = np.hypot((table["ra"] - ra) * np.cos(np.deg2rad(dec)), table["dec"] - dec)
        table["weight"][offset < 0.02] = 0.0
    results = {method: smpy.map_mass(table, method, weight_col="weight", smoothing=0, **TRUTH_SETTINGS)
               for method in ("kaiser_squires", "ks_plus")}
    kappa = binned_kappa(table, results["kaiser_squires"])
    weights = results["kaiser_squires"].grid.weights
    observed, gaps = weights > 0, weights == 0
    kappa -= kappa[observed].mean()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), layout="constrained")
    show(axes[0], kappa, "True convergence", cmap="magma")
    for ax, (method, result) in zip(axes[1:], results.items()):
        error = result.maps["E"] - result.maps["E"][observed].mean() - kappa
        im = show(ax, error, f"{NAMES[method]} error", cmap="RdBu_r", vmin=-0.04, vmax=0.04)
        print(f"{NAMES[method]}: RMS error in the holes {np.sqrt(np.mean(error[gaps] ** 2)):.4f}")
    for ax in axes:
        ax.contour(gaps, levels=[0.5], colors="limegreen", linewidths=1)
    fig.colorbar(im, ax=axes[1:], label="Map minus true convergence")
    fig.savefig(OUTPUT / "holes.png", dpi=120)
    plt.close(fig)

def null_catalog(table, seed):
    """Prepare a randomly rotated catalog and its SNR shuffle seed.

    Parameters
    ----------
    table : `astropy.table.Table`
        Example catalog with response-corrected shear components.
    seed : `int`
        Seed for this realization.

    Returns
    -------
    rotated : `astropy.table.Table`
        Copy with randomized shear angles.
    shuffle_seed : `int`
        Seed for the orientation shuffles of the rotated catalog.
    """
    rotation, shuffles = np.random.SeedSequence(seed).spawn(2)
    angles = np.random.default_rng(rotation).uniform(0, np.pi, len(table))
    signal = table["g1_Rinv"] + 1j * table["g2_Rinv"]
    shear = signal * np.exp(2j * angles)
    rotated = table.copy()
    rotated["g1_Rinv"], rotated["g2_Rinv"] = shear.real, shear.imag
    return rotated, int(shuffles.generate_state(1, dtype=np.uint64)[0])

def snr_calibration(catalogs=10):
    """Measure the SNR spread in catalogs without coherent lensing.

    Parameters
    ----------
    catalogs : `int`, optional
        Number of independent null catalogs to pool.
    """
    table = Table.read(CATALOG, hdu=1)["ra", "dec", "g1_Rinv", "g2_Rinv", "weight"]
    settings = dict(g1_col="g1_Rinv", g2_col="g2_Rinv", weight_col="weight", pixel_scale=0.4, create_snr=True)
    maps = {method: [] for method in NAMES}
    for seed in range(catalogs):
        rotated, shuffle_seed = null_catalog(table, seed)
        for method in NAMES:
            result = smpy.map_mass(rotated, method, snr={"seed": shuffle_seed}, **settings)
            maps[method].append(result.snr["E"])
    _plot_snr(maps)

def _plot_snr(maps):
    """Plot pooled E-mode SNR distributions for the null catalogs."""
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    bins = np.linspace(-5, 5, 41)
    for method, snr in maps.items():
        spreads = np.std(snr, axis=(1, 2))
        ax.hist(np.ravel(snr), bins, density=True, histtype="step", linewidth=1.5,
                label=f"{NAMES[method]} (spread {np.std(snr):.2f})")
        print(f"{NAMES[method]}: pooled SNR spread {np.std(snr):.3f}, mean {np.mean(snr):+.3f}; "
              f"spread of single maps {spreads.mean():.3f} +- {spreads.std():.3f}")
    ax.plot(bins, norm.pdf(bins), color="black", linestyle="--", label="Unit normal")
    ax.set_xlabel("E-mode SNR of a catalog without lensing signal")
    ax.set_ylabel("Fraction of pixels per unit SNR")
    ax.legend(loc="upper left")
    fig.savefig(OUTPUT / "snr_calibration.png", dpi=120)
    plt.close(fig)

if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    truth_recovery(truth_catalog())
    holes(truth_catalog())
    snr_calibration()
