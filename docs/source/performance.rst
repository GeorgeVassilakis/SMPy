Performance
===========

The timings below are for `smpy.map_mass` with default settings, made by
``validation/performance.py`` on an Apple M4 Pro with Python 3.12, NumPy 2.2
and SciPy 1.15. Each catalog holds ten galaxies of pure shape noise per map
pixel, in pixel coordinates, and each time includes binning the catalog.

.. list-table::
   :header-rows: 1

   * - Map
     - Galaxies
     - Kaiser-Squires
     - Aperture mass
     - KS+
   * - 64 x 64
     - 40,960
     - 0.006 s
     - 0.011 s
     - 0.8 s
   * - 128 x 128
     - 163,840
     - 0.015 s
     - 0.030 s
     - 3.4 s
   * - 256 x 256
     - 655,360
     - 0.053 s
     - 0.11 s
     - 19 s
   * - 512 x 512
     - 2,621,440
     - 0.21 s
     - 0.41 s
     - 106 s
   * - 1024 x 1024
     - 10,485,760
     - 0.90 s
     - 1.8 s
     - 506 s

On the cluster field of the example catalog, a 57 x 38 map of 8,767 galaxies in
RA/Dec with weights, as in Figure 1 of the paper, a map takes 0.0042 s with
Kaiser-Squires, 0.0077 s with aperture mass and 0.70 s with KS+.

.. image:: _static/performance/scaling.png
   :alt: Time per map against the number of map pixels for the three
         methods, on logarithmic axes.

Kaiser-Squires and aperture mass take a time close to proportional to the
number of pixels and galaxies. Aperture mass convolves the shear with a kernel
of radius ``truncation * filter_scale``, so its time also grows with the square
of that radius.

KS+ runs ``inpainting_iterations`` iterations in each of its
``reduced_shear_iterations`` steps, 300 by default. Each iteration transforms
the map to and from the DCT and Fourier domains and takes two starlet
transforms, on a field padded to twice its size along each side. Its time is
proportional to the number of iterations and grows slightly faster than the
padded area.

Signal-to-noise maps
--------------------

An SNR map costs one shuffle, one binning and one map per shuffled catalog.
On the 256 x 256 map, each shuffle takes 0.076 s for Kaiser-Squires, 0.13 s
for aperture mass and 20 s for KS+. With the default 100 shuffles, a
Kaiser-Squires SNR map of 1024 x 1024 pixels therefore takes about two minutes,
and a KS+ SNR map about 14 hours.

KS+ SNR maps of large fields are the slow case. Their time is proportional to
``num_shuffles``, the number of pixels and the number of KS+ iterations. The
noise estimated from N shuffles has a relative uncertainty of about
1/sqrt(2(N - 1)): 7% for 100 shuffles and 10% for 50.

Memory
------

The NumPy backend holds one shuffled catalog at a time and two noise maps
per shuffle. These maps take 1.6 GB for 100 shuffles of a 1024 x 1024 map.
The JAX backend accumulates the variance as it goes. KS+ also holds the
starlet bands of its padded field.

JAX backend
-----------

The optional JAX backend bins shear and computes mass and signal-to-noise
maps with JAX. The first call for each method, grid shape and catalog size
compiles the kernels it needs. Later calls with matching settings reuse the
compiled code.

The timings below are for `smpy.map_mass` on XTX, a server with AMD EPYC 9455
processors and NVIDIA B200 GPUs. Each run was given 16 cores, and the GPU
run one B200. The runs used Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1 and
JAX 0.12.1. All timings use float64, start with an in-memory table and end
with NumPy E and B maps. KS+ uses its default 100 inpainting iterations and
three reduced-shear iterations.

On one B200, repeated KS+ maps were 5.2 times faster than NumPy on the
cluster, 26.4 times faster on the 5 x 5 degree field and 44.5 times faster
on the 10 x 10 degree field. On the largest field, Kaiser-Squires and
aperture mass were 3.6 and 3.8 times faster, respectively. For a single
map of the cluster, NumPy was faster for all three methods.

.. image:: _static/performance/jax-speedup.png
   :alt: Median time per map and GPU speedup over NumPy for each method.
         KS+ shows the largest gain, reaching 44.5 times on the largest field.

Each cell gives the median time in seconds of three calls after the first.
The first call is in parentheses and includes JAX compilation where
applicable. Device initialization is excluded.

.. list-table::
   :header-rows: 1

   * - Catalog
     - Map
     - Method
     - NumPy
     - JAX on CPU
     - JAX on one B200
   * - Cluster, 8,767 galaxies
     - 57 x 38
     - Kaiser-Squires
     - 0.00600 (0.00769)
     - 0.00558 (0.247)
     - 0.00648 (0.891)
   * -
     -
     - Aperture mass
     - 0.00918 (0.00934)
     - 0.00564 (0.198)
     - 0.00630 (0.726)
   * -
     -
     - KS+
     - 0.700 (0.700)
     - 0.414 (1.10)
     - 0.134 (1.68)
   * - 5 x 5 degree field, 1,458,000 galaxies
     - 150 x 150
     - Kaiser-Squires
     - 0.122 (0.125)
     - 0.0587 (0.281)
     - 0.0380 (1.80)
   * -
     -
     - Aperture mass
     - 0.134 (0.136)
     - 0.0523 (0.270)
     - 0.0373 (1.86)
   * -
     -
     - KS+
     - 4.19 (4.19)
     - 3.58 (5.02)
     - 0.159 (2.76)
   * - 10 x 10 degree field, 10,800,000 galaxies
     - 300 x 300
     - Kaiser-Squires
     - 0.924 (0.923)
     - 0.503 (0.660)
     - 0.257 (1.66)
   * -
     -
     - Aperture mass
     - 0.962 (0.962)
     - 0.502 (0.721)
     - 0.256 (1.87)
   * -
     -
     - KS+
     - 19.7 (19.6)
     - 29.4 (30.0)
     - 0.443 (2.59)

With 16 CPU cores available, JAX took about half as long as NumPy for
Kaiser-Squires and aperture mass on both simulated fields. For KS+ on the
largest field it took 1.5 times as long. On a single core, JAX took
0.081 s for Kaiser-Squires, 0.072 s for aperture mass and 15.1 s for KS+
on the 5 x 5 degree field. NumPy took 4.29 s for KS+ on the same core.

A KS+ SNR map of the cluster with 20 orientation shuffles took 14.6 s with
NumPy, 8.72 s with JAX on CPU and 2.89 s on the B200. Each timing covers
one call after the cluster maps above, including the first compilation
of the JAX shuffle operations.

With the shear grid of the 10 x 10 degree field already on the B200,
a repeated KS+ call to `smpy.jax.ArrayMapper.map_grid` took 0.209 s.
Computing the mean of the squared E and B maps and its gradient with
respect to both shear grids took 0.824 s per repeated call.

The cluster is the bundled example FITS catalog. The two fields are seeded
mocks with shape noise, varying weights, masked holes and known shear modes.
Their sizes and galaxy densities follow the scales used in two Euclid
studies:

* 5 x 5 degrees with 16.2 galaxies per square arcminute, as in
  `Euclid preparation LXXXV <https://doi.org/10.1051/0004-6361/202557573>`_.
* 10 x 10 degrees with 30 galaxies per square arcminute, as in
  `Pires et al. (2020) <https://arxiv.org/abs/1910.03106>`_.

Run each command from the checkout root with the dependencies in
:doc:`installation`. The GPU run requires CUDA-enabled JAX.

.. code-block:: bash

   export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   CUDA_VISIBLE_DEVICES="" taskset -c 48-63 python validation/jax_performance.py \
       --backend numpy --repeats 3 --output numpy.json
   CUDA_VISIBLE_DEVICES="" taskset -c 0-15 python validation/jax_performance.py \
       --backend jax-cpu --repeats 3 --output jax-cpu.json
   CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
       taskset -c 32-47 python validation/jax_performance.py \
       --backend jax-gpu --repeats 3 --gradient --output jax-gpu.json

For the SNR timings, add ``--case cluster --snr-shuffles 20`` to each
command. For the one-core timings, use ``taskset -c 0`` and add
``--case euclid``, which selects the 5 x 5 degree field. Give each run its
own JSON output path.
