Utilities
=========

Helper functions for data handling and analysis.

Utility functions for loading catalogs, peak finding and tangential shear.

Data I/O
--------

.. autosummary::
   :toctree: ../_autosummary
   :nosignatures:

   smpy.utils.load_shear_data

Analysis Tools
--------------

For sky positions, call ``g1g2_to_gt_gc`` with ``coord_system="radec"`` and
local west/north shear components. The default assumes Cartesian pixels.
The cross component now has the same sign as the aperture-mass B mode,
reversing the sign returned by earlier versions of this utility.

.. autosummary::
   :toctree: ../_autosummary
   :nosignatures:

   smpy.utils.find_peaks2d
   smpy.utils.g1g2_to_gt_gc
