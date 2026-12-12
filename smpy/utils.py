"""Utility functions for SMPy mass mapping operations.

This module provides catalog loading, peak detection and tangential shear
utilities used throughout the SMPy package.
"""

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table

from smpy.coordinates.radec import unproject

def load_shear_data(catalog, coord1_col, coord2_col, g1_col, g2_col, weight_col=None, hdu=0,
                    coord_unit=None):
    """Load a shear catalog with standardized column names.

    Return the catalog as a pandas DataFrame with standardized column names
    for use in mass mapping operations.

    Parameters
    ----------
    catalog : `str`, `pathlib.Path`, or `astropy.table.Table`
        Catalog table, or the path to a FITS file.
    coord1_col : `str`
        Name of first coordinate column (e.g., 'ra' or 'x').
    coord2_col : `str`
        Name of second coordinate column (e.g., 'dec' or 'y').
    g1_col : `str`
        Name of g1 shear component column.
    g2_col : `str`
        Name of g2 shear component column.
    weight_col : `str`, optional
        Name of the nonnegative weight column. If `None`, use unit weights.
    hdu : `int`, optional
        HDU number to read when ``catalog`` is a FITS file path.
    coord_unit : `str`, optional
        Unit of the coordinates, such as 'deg'. Coordinate columns that
        declare a unit are converted to it, and columns without one are taken
        to be in it. If None, coordinates are used as they are.

    Returns
    -------
    shear_data : `pandas.DataFrame`
        DataFrame with standardized column names: 'coord1', 'coord2', 'g1',
        'g2', 'weight'.

    Raises
    ------
    IndexError
        If specified HDU is not found in the FITS file.
    KeyError
        If required columns are not found in the catalog.
    ValueError
        If a coordinate column declares a unit that cannot be converted to
        ``coord_unit``, a used column has NaN, infinite or masked values,
        or a weight is negative.
    """
    if isinstance(catalog, Table):
        shear_catalog = catalog
    else:
        try:
            shear_catalog = Table.read(catalog, hdu=hdu)
        except IndexError:
            raise IndexError(f"HDU {hdu} not found in {catalog}")

    # Convert to pandas DataFrame with generic column names
    try:
        shear_df = pd.DataFrame({
            'coord1': shear_catalog[coord1_col],
            'coord2': shear_catalog[coord2_col],
            'g1': shear_catalog[g1_col],
            'g2': shear_catalog[g2_col],
        })
    except KeyError as e:
        raise KeyError(f"Column {e} not found in HDU {hdu}. Available columns: {shear_catalog.colnames}")

    # Add weights (unit weights if not specified)
    if weight_col is None:
        shear_df['weight'] = np.ones(len(shear_df))
    else:
        shear_df['weight'] = shear_catalog[weight_col]

    names = dict(coord1=coord1_col, coord2=coord2_col, g1=g1_col, g2=g2_col, weight=weight_col)
    for key, name in names.items():
        bad = np.count_nonzero(~np.isfinite(shear_df[key]))
        if bad:
            raise ValueError(f"Column '{name}' has {bad} NaN, infinite or masked values")

    negative = np.count_nonzero(shear_df["weight"] < 0)
    if negative:
        raise ValueError(f"Column '{weight_col}' has {negative} negative weight{'s' if negative > 1 else ''}")

    if coord_unit is not None:
        for key in ('coord1', 'coord2'):
            unit = shear_catalog[names[key]].unit
            if unit is None:
                continue
            if not unit.is_equivalent(coord_unit):
                raise ValueError(f"Column '{names[key]}' has unit '{unit}', which is not convertible to "
                                 f"{coord_unit}; give it a standard unit, or none for {coord_unit}")
            shear_df[key] = u.Quantity(shear_df[key].to_numpy(), unit).to_value(coord_unit)

    return shear_df

def find_peaks2d(image, threshold=None, verbose=False, true_boundaries=None, scaled_boundaries=None):
    """Identify peaks in a 2D array above a specified threshold.

    Find local maxima in a 2D image where each peak pixel has a value
    greater than all 8 neighboring pixels. NaN pixels are never peaks and do
    not hide their neighbors. Refactored from cosmostat/lenspack.

    Parameters
    ----------
    image : `numpy.ndarray`
        2D input map for peak detection.
    threshold : `float`, optional
        Detection threshold. If None, uses the minimum of the non-NaN pixels.
    verbose : `bool`, optional
        Whether to print peak information.
    true_boundaries : `dict`, optional
        True coordinate boundaries for position conversion.
    scaled_boundaries : `dict`, optional
        Scaled coordinate boundaries for position conversion.

    Returns
    -------
    X : `numpy.ndarray`
        Peak pixel indices in x-direction.
    Y : `numpy.ndarray`
        Peak pixel indices in y-direction.
    heights : `numpy.ndarray`
        Peak values sorted in descending order.
    coords : `list` or None
        Peak coordinates in true coordinate system if boundaries provided,
        otherwise None.
    """
    image = np.atleast_2d(image)
    threshold = threshold if threshold is not None else np.nanmin(image)

    # Pad the image for border peak checks; NaN pixels count as lower than all
    padded_image = np.pad(np.where(np.isnan(image), -np.inf, image), pad_width=1, mode='constant',
                          constant_values=-np.inf)

    # Check for peaks by comparing to neighbors
    is_peak = (
        (padded_image[1:-1, 1:-1] > padded_image[:-2, :-2]) &
        (padded_image[1:-1, 1:-1] > padded_image[:-2, 1:-1]) &
        (padded_image[1:-1, 1:-1] > padded_image[:-2, 2:]) &
        (padded_image[1:-1, 1:-1] > padded_image[1:-1, :-2]) &
        (padded_image[1:-1, 1:-1] > padded_image[1:-1, 2:]) &
        (padded_image[1:-1, 1:-1] > padded_image[2:, :-2]) &
        (padded_image[1:-1, 1:-1] > padded_image[2:, 1:-1]) &
        (padded_image[1:-1, 1:-1] > padded_image[2:, 2:])
    )

    # Apply threshold
    peaks_mask = is_peak & (image >= threshold)

    # Get peak coordinates and heights
    Y, X = np.nonzero(peaks_mask)
    heights = image[Y, X]

    # Sort peaks by height in descending order
    sort_indices = np.argsort(-heights)
    X = X[sort_indices]
    Y = Y[sort_indices]
    heights = heights[sort_indices]

    # Convert pixel coordinates to true coordinates if boundaries are provided
    coords = None
    if verbose and true_boundaries and scaled_boundaries:
        coords = []
        coord_system = 'pixel' if 'X' in true_boundaries['coord1_name'] else 'radec'

        for x, y in zip(X, Y):
            # Convert pixel indices to scaled coordinates
            scaled_coord1 = scaled_boundaries['coord1_min'] + (x + 0.5) * (
                scaled_boundaries['coord1_max'] - scaled_boundaries['coord1_min']
            ) / image.shape[1]

            scaled_coord2 = scaled_boundaries['coord2_min'] + (y + 0.5) * (
                scaled_boundaries['coord2_max'] - scaled_boundaries['coord2_min']
            ) / image.shape[0]

            # RA/Dec maps lie on the tangent plane; pixel coordinates are not
            # transformed
            if coord_system == 'radec':
                coords.append(unproject(scaled_coord1, scaled_coord2, true_boundaries['coord1_center'],
                                        true_boundaries['coord2_center']))
            else:
                coords.append((scaled_coord1, scaled_coord2))

        # Print peak information with appropriate coordinate labels
        if coord_system == 'radec':
            coord1_label, coord2_label = 'RA', 'Dec'
        else:
            coord1_label, coord2_label = 'X', 'Y'

        print("\nDetected Peaks:")
        print("-" * 60)
        print(f"{'Peak #':<8}{'Value':<12}{coord1_label:<12}{coord2_label:<12}")
        print("-" * 60)
        for i, ((c1, c2), height) in enumerate(zip(coords, heights), 1):
            print(f"{i:<8}{height:.<12.5f}{c1:.<12.5f}{c2:.<12.5f}")
        print("-" * 60)

    return X, Y, heights, coords

def g1g2_to_gt_gc(g1, g2, coord1, coord2, center_coord1, center_coord2, pix_coord1=100, *,
                  coord_system="pixel"):
    """Resolve shear along the tangential and cross directions.

    Parameters
    ----------
    g1, g2 : `numpy.ndarray`
        Shear components per source or grid cell. For sky positions the
        axes at each source point west and north, respectively.
    coord1, coord2 : `numpy.ndarray`
        Pixel x and y, or RA and Dec in degrees. Supply one pair per
        shear or separate x and y axes for a two-dimensional grid.
    center_coord1, center_coord2 : `float`
        Center in the same coordinates.
    pix_coord1 : `int`, optional
        Width of a legacy pixel grid constructed from coordinate ranges.
        Ignored when positions are supplied for each shear.
    coord_system : `str`, optional
        'pixel' (default) for Cartesian positions or 'radec' for sky
        positions on the sphere.

    Returns
    -------
    gt : `numpy.ndarray`
        Tangential shear component.
    gc : `numpy.ndarray`
        Cross shear component with the sign used by aperture mass.
    phi : `numpy.ndarray`
        Outward radial angle in radians from the first axis towards the
        second. All three outputs are NaN where the radius has no direction.

    Notes
    -----
    The spin-2 rotation is gt + i gc = -(g1 + i g2) exp(-2i phi).
    """
    g1, g2 = np.broadcast_arrays(g1, g2)
    x, y = np.asarray(coord1, dtype=float), np.asarray(coord2, dtype=float)
    if g1.ndim == 2 and x.ndim == y.ndim == 1:
        ny, nx = g1.shape
        if (x.size, y.size) != (nx, ny) and coord_system == "pixel" and pix_coord1 == nx:
            x = np.linspace(x.min(), x.max(), nx)
            y = np.linspace(y.min(), y.max(), ny)
        x, y = np.meshgrid(x, y)

    if coord_system == "radec":
        sources = SkyCoord(x, y, unit="deg")
        center = SkyCoord(center_coord1, center_coord2, unit="deg")
        # Position angle points toward the lens, east of local north.
        phi = sources.position_angle(center).rad - np.pi / 2
        separation = sources.separation(center).rad
        defined = (separation > 0) & (separation < np.pi)
    elif coord_system == "pixel":
        dx, dy = x - center_coord1, y - center_coord2
        phi = np.arctan2(dy, dx)
        defined = (dx != 0) | (dy != 0)
    else:
        raise ValueError("coord_system must be 'pixel' or 'radec'")

    phi = np.where(defined, phi, np.nan)
    shear = -(g1 + 1j * g2) * np.exp(-2j * phi)
    return shear.real, shear.imag, phi
