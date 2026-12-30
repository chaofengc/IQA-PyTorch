# Results calibration

PyIQA checks metric implementations against independent reference scores on **nine image pairs**. Open the [calibration summary](./calibration_summary.csv) to compare scores by image, or see [how to run the checks](#run-the-checks).

## Read the results

Each image column identifies a matching file in [ref_dir](./ref_dir/) and [dist_dir](./dist_dir/). In the summary, the metric name identifies the reference row and `(ours)` identifies the PyIQA row. A blank cell means no score is available. A zero is a measured value.

`Mean` averages all available image scores in the row. `MAE` gives the mean absolute error on each `(ours)` row using only images with both a reference and a PyIQA score. Both columns use the displayed four-decimal scores and round the result to five decimals.

The [reference CSV](./results_official.csv) covers 42 metrics on the five TID2013 pairs and 34 on all four generated pairs. All 32 MATLAB metrics were evaluated in native MATLAB R2026b Update 4 on all nine pairs. DISTS and LPIPS also have scores for all nine pairs. See the [reproduction notes](./MatlabReproduceNote.md) for sources, preprocessing and compatibility details.

### Selected results across all nine pairs

These absolute differences use the four-decimal scores in the summary. Compare errors within each metric because score scales differ.

| Metric | Mean absolute error | Largest absolute error | Image with largest error |
| --- | ---: | ---: | --- |
| BRISQUE | 0.00043 | 0.0027 | [I19.bmp](./dist_dir/I19.bmp) |
| BRISQUE (toolbox) | 0.00506 | 0.0199 | [I19.bmp](./dist_dir/I19.bmp) |
| NIQE | 0.00228 | 0.0134 | [S640x384.png](./dist_dir/S640x384.png) |
| NIQE (toolbox) | 0.00042 | 0.0031 | [I19.bmp](./dist_dir/I19.bmp) |
| ILNIQE | 0.01849 | 0.0976 | [I19.bmp](./dist_dir/I19.bmp) |
| NRQM | 0.00048 | 0.0021 | [S256x256.png](./dist_dir/S256x256.png) |
| PI | 0.00032 | 0.0013 | [I03.bmp](./dist_dir/I03.bmp) |
| PIQE | 0.00026 | 0.0008 | [S481x321.png](./dist_dir/S481x321.png) |
| MAD | 0.00706 | 0.0367 | [I06.bmp](./dist_dir/I06.bmp) |
| SSIM | 0.00010 | 0.0004 | [I03.bmp](./dist_dir/I03.bmp) |
| VSI | 0.00000 | 0.0000 | All tied |

### MATLAB and PyIQA scores for 12 traditional metrics

The first nine metrics use a reference image. The last three use only the distorted image. Each mean covers all nine cases. A zero MAE means the scores agree to four decimal places. See the [official scores](./results_official.csv) and [paired results](./calibration_summary.csv) for individual images.

| Metric | MATLAB mean | PyIQA mean | MAE | Largest absolute error |
| --- | ---: | ---: | ---: | ---: |
| `iw_ssim` | 0.90316 | 0.90316 | 0.00000 | 0.0000 |
| `iw_psnr` | 37.41629 | 37.41627 | 0.00002 | 0.0001 |
| `haarpsi` | 0.73526 | 0.73526 | 0.00000 | 0.0000 |
| `mdsi` | 0.31456 | 0.31456 | 0.00000 | 0.0000 |
| `srsim` | 0.95402 | 0.95402 | 0.00000 | 0.0000 |
| `vifp` | 0.66162 | 0.66161 | 0.00001 | 0.0001 |
| `uqi` | 0.81358 | 0.81358 | 0.00000 | 0.0000 |
| `psnr_hvs` | 33.63810 | 33.63810 | 0.00000 | 0.0000 |
| `psnr_hvsm` | 39.49886 | 39.49886 | 0.00000 | 0.0000 |
| `bliinds2` | 36.61111 | 36.61111 | 0.00000 | 0.0000 |
| `diivine` | 26.72370 | 26.72269 | 0.00128 | 0.0094 |
| `sseq` | 23.40708 | 23.40649 | 0.00168 | 0.0054 |

### DSS

Across all nine pairs, the largest absolute differences from the authors’ MATLAB implementation were 1.05e-8 on CPU and 2.14e-7 on Apple MPS using float32 inputs. The DSS regression test checks unrounded scores with an absolute tolerance of 1e-6.

DSS pools at least one block when fewer than ten complete blocks are available. This keeps scores finite for tiny images where the MATLAB implementation averages an empty selection.

## Image pairs

The five **TID2013** photographs are 512 × 384 pixels. Their filenames are `I03.bmp`, `I04.bmp`, `I06.bmp`, `I08.bmp` and `I19.bmp`.

The four **generated pairs** cover square, portrait, landscape and odd dimensions. Each reference combines texture, a frequency sweep and concentric rings. The distorted version adds independent Gaussian noise to each RGB channel before 8-bit quantization.

| Width × height | Reference | Distorted | Noise σ (8-bit levels) | RGB PSNR (dB) |
| --- | --- | --- | ---: | ---: |
| 256 × 256 | [Original](./ref_dir/S256x256.png) | [Noisy](./dist_dir/S256x256.png) | 3 | 38.58 |
| 320 × 448 | [Original](./ref_dir/S320x448.png) | [Noisy](./dist_dir/S320x448.png) | 7 | 31.32 |
| 481 × 321 | [Original](./ref_dir/S481x321.png) | [Noisy](./dist_dir/S481x321.png) | 12 | 26.68 |
| 640 × 384 | [Original](./ref_dir/S640x384.png) | [Noisy](./dist_dir/S640x384.png) | 5 | 34.28 |

## Run the checks

From the repository root, run the full calibration suite or select one metric.

```sh
python -m pytest tests/test_metric_general.py -m calibration
python -m pytest 'tests/test_metric_general.py::test_match_official_with_given_cases[niqe]'
```

The [test](../tests/test_metric_general.py) groups pairs by shape, checks that each score is finite and compares available references before rounding. Every metric uses the same limit. A score passes when its absolute error is at most `0.01 + 0.06 × abs(reference)`.

Each run **updates the selected rows in** [calibration_summary.csv](./calibration_summary.csv). The reference CSV stays unchanged. Some metrics download pretrained weights on first use.

The PNGs are included in the repository. To recreate them, run `python scripts/generate_calibration_pairs.py`. The [generator](../scripts/generate_calibration_pairs.py) overwrites only the four generated pairs.

## Historical comparisons

These measurements use only the original five BMP pairs and are outside the CSV-based tests. For directory-based metrics, exclude the generated PNGs when reproducing these scores.

| Metric | Reference | PyIQA |
| --- | ---: | ---: |
| [FID](https://github.com/GaParmar/clean-fid) (`legacy_pytorch`) | 225.3678 | 225.3679 |
| FID (`clean`) | 220.5819 | 220.5819 |
| [Inception Score](https://github.com/toshas/torch-fidelity) (one split) | 2.8300 | 2.8303 |

PieAPP matched the reference to four decimal places on all five images.

| Metric | I03 | I04 | I06 | I08 | I19 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PieAPP | 4.2976 | 3.9088 | 2.2620 | 1.4274 | 3.4188 |
