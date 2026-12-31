Score images with Python
========================

Your first score
----------------

This example runs on CPU without files or model downloads. Each pixel
differs by 0.1 on a scale from 0 to 1, so the mean squared error is 0.01
and the peak signal-to-noise ratio (PSNR) is 20 dB.

.. code-block:: python

   import torch
   import pyiqa

   target = torch.full((1, 3, 32, 32), 0.1)
   reference = torch.zeros_like(target)
   psnr = pyiqa.create_metric('psnr', device='cpu')
   print(f'{psnr(target, reference).item():.2f} dB')  # 20.00 dB

Use RGB floating-point tensors in ``[0, 1]`` with shape ``(N, C, H, W)``.
Add a batch dimension with ``image.unsqueeze(0)`` for a single ``(C, H, W)``
image. Only some metrics accept grayscale tensors. Reuse the same metric
instance across batches to avoid reloading its model.

Choose a metric
---------------

Check the input type, score direction, minimum size and batch support
without constructing a model. Unknown capabilities are reported as ``None``.

.. code-block:: python

   import pyiqa

   print(pyiqa.get_metric_info('lpips'))
   print(pyiqa.list_models(metric_mode='NR', input_type='image', supports_batch=True))

A lower LPIPS distance means a closer match. Higher PSNR means a closer
match. Use ``lower_better`` to decide how to sort scores, and compare
results using the same metric and settings. See the :doc:`metric_reference`
for defaults and :doc:`ModelCard` for model-specific instructions.

Score a batch
-------------

Full-reference (FR) metrics take the target first and reference second.
For PSNR, use matching image dimensions. This batch contains two targets
with different errors.

.. code-block:: python

   import torch
   import pyiqa

   target = torch.tensor([0.1, 0.01]).view(2, 1, 1, 1).expand(2, 3, 32, 32)
   reference = torch.zeros_like(target)
   psnr = pyiqa.create_metric('psnr', device='cpu')
   scores = psnr(target, reference).reshape(-1)
   print([round(value, 2) for value in scores.tolist()])  # [20.0, 40.0]

Use ``.item()`` only for a single score. Per-image scores commonly have
shape ``(N,)`` or ``(N, 1)``.

Read images from disk
---------------------

Image paths are decoded as RGB. Replace these paths with your own or run
from the repository root. Entropy is a no-reference (NR) metric and takes
one image. Higher entropy can also indicate noise.

.. code-block:: python

   import pyiqa

   target = 'ResultsCalibra/dist_dir/I03.bmp'
   reference = 'ResultsCalibra/ref_dir/I03.bmp'
   print(pyiqa.create_metric('psnr')(target, reference).item())
   print(pyiqa.create_metric('entropy')(target).item())

For folder traversal and score export, see :doc:`cli`.

Use a metric as a loss
----------------------

Inference disables gradients by default. Choose a differentiable metric,
enable ``as_loss`` and minimize the score for a distance or one minus the
score for a similarity such as SSIM.

.. code-block:: python

   import torch
   import pyiqa

   target = torch.full((1, 3, 32, 32), 0.4, requires_grad=True)
   reference = torch.full_like(target, 0.5)
   similarity = pyiqa.create_metric('ssimc', device='cpu', as_loss=True)
   loss = 1 - similarity(target, reference)
   loss.backward()
   print(target.grad.norm().item())

A scalar ``loss_weight`` scales the reduced score and its gradients. For
scores shaped ``(N,)`` or ``(N, 1)``, supply a tensor of N weights on the
same device as the scores. The weighted mean divides the sum of weighted
scores by the sum of weights. A zero total weight produces zero loss
and zero score gradients. Set ``loss_reduction='none'`` to retain
individual weighted scores.

Load custom weights
-------------------

Pass architecture options to ``create_metric``. For a local MUSIQ checkpoint,
disable the default pretrained weights and replace the path below. Use
``weight_keys='params'`` for a checkpoint containing a ``params`` entry or
``weight_keys=None`` for a plain state dictionary.

.. code-block:: python

   import pyiqa

   metric = pyiqa.create_metric('musiq', pretrained=False, device='cpu')
   metric.load_weights('path/to/checkpoint.pth', weight_keys='params')

Compare image collections
-------------------------

FID produces one distance for two collections. Replace these directories
with your own. The first run may download pretrained weights.

.. code-block:: python

   import pyiqa

   fid = pyiqa.create_metric('fid')
   score = fid('./generated_images', './reference_images')
   print(score)

FID also accepts supported precomputed statistics. Match the feature
extractor, preprocessing mode and reference statistics when comparing
results. See the :doc:`ModelCard` and
`clean-fid documentation <https://github.com/GaParmar/clean-fid>`_.
