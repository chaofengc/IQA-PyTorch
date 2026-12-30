Comparing SSIM across implementations
=====================================

The metric name alone does not specify a complete evaluation protocol. Before
comparing pyiqa SSIM with scikit-image, MATLAB, or a published SR benchmark,
align preprocessing, local statistics, and score aggregation. A numerical
difference by itself does not establish an implementation bug.

Current pyiqa behavior
----------------------

The following describes the ``SSIM`` architecture and its shared preprocessing:

* Inputs use ``(N, C, H, W)`` layout, with matching shapes and values in [0, 1].
* ``test_y_channel=True`` converts three-channel RGB inputs to luminance;
  ``color_space='yiq'`` is the architecture default. ``ssimc`` evaluates color
  channels instead. A one-channel input is not converted from RGB.
* ``crop_border`` removes pixels from each edge before preprocessing. Record
  this separately from the local SSIM window's boundary treatment.
* Preprocessing scales to a data range of 255 and rounds the values. Local
  statistics are then calculated in float64. Comparing this with unrounded
  floating-point inputs in another library can produce different results.
* The default local window is an 11 x 11 Gaussian with sigma 1.5. Filtering
  uses ``valid`` support, and variances/covariance use population moments.
* The constants are K1=0.01 and K2=0.03. The contrast-structure term is clamped
  to be nonnegative before multiplication by the luminance term; this can
  matter for strongly anticorrelated inputs.
* ``downsample=False`` is the default. When enabled, the implementation uses
  average pooling only if ``max(1, round(min(H, W) / 256)) > 1``. Consequently,
  enabling this option does not necessarily change scores for small images.
* The architecture returns one score per image by averaging the spatial and
  channel dimensions. Report how these per-image scores are aggregated over
  the dataset as well.

Make settings explicit
----------------------

For an SR experiment using luminance, choose the color space and crop according
to the benchmark protocol rather than assuming the architecture defaults match
the benchmark. For example, these are explicit choices, not a universal SR
evaluation prescription:

.. code-block:: python

   import pyiqa

   metric = pyiqa.create_metric(
       'ssim',
       test_y_channel=True,
       color_space='ycbcr',
       crop_border=4,
       downsample=False,
       device='cpu',
   )

For a controlled cross-library comparison, start with one grayscale image pair
and disable optional downsampling and border cropping. Use the same quantized
pixels in both libraries. For scikit-image, explicitly set ``data_range``,
``gaussian_weights=True``, ``sigma=1.5``, ``win_size=11``,
``use_sample_covariance=False``, K1 and K2. Do not pass a batch dimension as an
image axis. For color comparisons, also align channel order, luminance
conversion, and channel aggregation. Matching those options still does not
remove pyiqa's nonnegative contrast-structure convention.

MATLAB's built-in ``ssim`` and the original author's MATLAB SSIM scripts should
not be treated as interchangeable references. In the discussion linked below,
the maintainer explains that pyiqa prioritizes the original SSIM script and
identifies boundary handling as a source of differences from MATLAB's built-in
function. ``downsample=True`` alone is not a general compatibility switch.

What to include in a comparison report
--------------------------------------

Include library versions and the exact image pair (or a small redistributable
synthetic example), plus:

* input shape, dtype, value range, and image decoding/channel order;
* RGB or luminance evaluation and the color transform;
* quantization, border crop, and optional downsampling;
* window size, Gaussian sigma, covariance convention, and boundary support;
* per-image scores, dataset aggregation, and the observed absolute difference.

Use identical, mildly distorted, and border-distorted image pairs to separate
basic correctness from preprocessing and boundary effects. If a discrepancy
remains, share the minimal reproduction before changing metric defaults: such
changes can invalidate comparisons with existing benchmark results.

References
----------

* `Issue #236: SSIM implementation differences
  <https://github.com/chaofengc/IQA-PyTorch/issues/236>`_
* `SSIM architecture source
  <https://github.com/chaofengc/IQA-PyTorch/blob/main/pyiqa/archs/ssim_arch.py>`_
* `Shared RGB preprocessing
  <https://github.com/chaofengc/IQA-PyTorch/blob/main/pyiqa/matlab_utils/statistics.py#L13>`_
* `scikit-image structural_similarity API
  <https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity>`_
