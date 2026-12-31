Performance Benchmark and Calibration
==========================================

Run a benchmark
---------------

To compare predictions with human ratings, prepare the datasets using
:doc:`Dataset_Preparation` and run the script from the repository root.
Check the configured paths and splits first. Each requested metric runs
on every selected dataset.

.. code-block:: bash

   python benchmark_results.py -m psnr ssim -d csiq --batch_size 1
   python benchmark_results.py --metric_opt options/example_benchmark_metric_opts.yml -d tid2013 tid2008

Use ``--data_opt`` for custom dataset configurations, ``--save_result_path``
to save results and ``--use_gpu`` to request CUDA. The default is CPU.
For predictions on unlabeled images, use the :doc:`cli` instead.

Read the results
----------------

PLCC measures linear correlation with human scores. SRCC and KRCC measure
rank agreement. The script reports absolute correlations rounded to four
decimal places, so the table alone cannot tell you which score direction
to use. It removes NaN predictions and their corresponding labels, negates
lower-is-better predictions before correlation (except for PieAPP), and
computes PLCC without fitting a nonlinear mapping.

Evaluation protocol
-------------------

The tables use official models when available. For retrained models, the
standard training and evaluation datasets are listed below.

.. csv-table:: Evaluation protocol
   :header: "Metric type", "Train", "Test"

   "FR", "KADID-10k", "CSIQ, LIVE, TID2008, TID2013"
   "NR", "KonIQ-10k", "LIVEC, KonIQ-10k (official split), TID2013, SPAQ"
   "Aesthetic IQA", "AVA", "AVA (official split)"

We use one full image per prediction unless the model requires multiple
patches. Retrained models include ``cnniqa``, ``dbcnn``, ``hyperiqa``,
``nima`` and ``nima-vgg16-ava``.

Performance on FR benchmarks
----------------------------------------

.. csv-table:: FR benchmark
    :header-rows: 1
    :file: ../tests/FR_benchmark_results.csv

Performance on NR benchmarks
----------------------------------------

.. csv-table:: NR benchmark
    :header-rows: 1
    :file: ../tests/NR_benchmark_results.csv

Performance on image aesthetic benchmarks
------------------------------------------

.. csv-table:: IAA benchmark
    :header-rows: 1
    :file: ../tests/IAA_benchmark_results.csv


Performance on face benchmarks
----------------------------------------

.. csv-table:: Face benchmark
    :header-rows: 1
    :file: ../tests/Face_benchmark_results.csv

Implementation calibration
----------------------------------------

Calibration checks agreement with reference implementations on nine
bundled image pairs. Compare each reference row with the corresponding
PyIQA row. A smaller mean absolute error (MAE) indicates closer numerical
agreement. Run ``make test_cal`` from the checkout to update
``ResultsCalibra/calibration_summary.csv``.

.. csv-table:: Calibration
    :header-rows: 1
    :file: ../ResultsCalibra/calibration_summary.csv

Efficiency Benchmark 
----------------------------------------

.. csv-table:: Efficiency Benchmark 
    :header-rows: 1
    :file: ../tests/Efficiency_benchmark.csv