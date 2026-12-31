Score images from the command line
==================================

Run ``pyiqa --help`` for all options. These commands inspect the installed
metrics without downloading weights.

.. code-block:: console

   $ pyiqa -ls
   $ pyiqa --info lpips

Choose the inputs
-----------------

Replace the example paths with your own. Use ``-t`` for the image being
evaluated and ``-r`` for its reference. A no-reference metric ignores the
reference when mixed with full-reference metrics.

.. code-block:: bash

   pyiqa musiq -t image.png
   pyiqa psnr ssim entropy -t output.png -r original.png --verbose
   pyiqa fid_dinov2 -t generated/ -r originals/

* **Paired folders** must have identical relative image paths, including
  extensions and subdirectories. For example, ``output/a/01.png`` pairs with
  ``originals/a/01.png``. The CLI lists missing and extra paths before
  loading models. Two explicitly specified files can have different names.
* **Collection metrics** such as ``fid``, ``sfid`` and ``fid_dinov2`` compare
  distributions. The folders can have different counts unless you also request
  a paired metric. Use ``pyiqa inception_score -t generated/`` for one folder.
* **Special inputs and outputs** require the :doc:`Python API <examples>`.
  Use ``caption_list`` for ``clipscore`` and call ``fgresq_pair`` directly
  to get both quality scores, the rank and its probability.

Try the bundled images
----------------------

From the root of a :doc:`local checkout <installation>`, score nine pairs
on CPU without downloading model weights.

.. code-block:: bash

   pyiqa psnr ssim entropy -t ResultsCalibra/dist_dir -r ResultsCalibra/ref_dir \
       --device cpu --batch-size 4 --output scores.json

The summary should show approximately 27.21 for PSNR, 0.911 for SSIM and
7.28 for entropy. To inspect the first image and the overall averages, run

.. code-block:: python

   import json
   from pathlib import Path

   results = json.loads(Path('scores.json').read_text())
   print(results['images'][0]['scores'])
   print(results['summary'])

Use ``--verbose`` to print individual scores. Both output formats save the
per-image scores and summary even without this flag.

* JSON includes ``target``, ``reference`` and ``scores`` for each image.
  Collection metrics appear only in ``summary``.
* For CSV, use ``-o scores.csv``. The columns are
  ``metric,target,reference,statistic,value``. Summary rows are separate.
* Non-finite scores appear as JSON ``null`` or empty CSV fields. Check for
  identical images if PSNR is infinite.

Tune memory and throughput
--------------------------

.. code-block:: bash

   pyiqa musiq niqe -t images/ --sequential --num-workers 2 -o scores.csv

By default, image metrics share decoded inputs. If models exhaust device
memory, ``--sequential`` loads one at a time and reads the images again for
each metric. Use ``--device cpu`` to run on CPU.

Increase ``--batch-size`` from 1 for metrics with batch support. If any
selected metric requires a single image, the CLI rejects larger batches
before loading models. Check ``pyiqa --info METRIC`` or the
:doc:`metric_reference` for batch support and input types. Within
each batch, the loader groups matching shapes without resizing or padding
and restores sorted path order. Mixed sizes can reduce the effective batch
size. Use ``--num-workers`` to decode in worker processes. The default of
0 decodes in the main process. FID and Inception Score keep their own
loader defaults unless you explicitly set these options.
