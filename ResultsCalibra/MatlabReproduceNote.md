# Reproducing reference scores

See [Results calibration](./ResultsCalibra.md) for the image pairs, scores and test commands.

## MATLAB filtering conventions

- [conv2](https://www.mathworks.com/help/matlab/ref/conv2.html) performs convolution. Rotate the kernel by 180° when implementing it with PyTorch cross-correlation.
- [imfilter](https://www.mathworks.com/help/images/ref/imfilter.html) defaults to correlation and zero padding. Its symmetric padding repeats the boundary pixel.

## TID2013 pairs

| Metric | Reproduction details |
| --- | --- |
| CKDN | The original paper uses degraded images as references. |
| SSIM, MS-SSIM, VIF and GMSD | Convert RGB to grayscale with MATLAB `rgb2gray`. Disable automatic downsampling for single-scale SSIM. |
| CW-SSIM | Use grayscale, four pyramid levels and eight orientations. |
| PSNR | Use all three RGB channels with scikit-image `peak_signal_noise_ratio`. |
| NLPD | Convert uint8 RGB to grayscale before scaling to [0, 1]. |
| VSI | The recorded comparison uses IQA-Optimization. Differences include resizing to 256 × 256 for SDSP, restoring the original size, Lab conversion, downsampling and the saliency grid bounds (−127 to 128 versus −128 to 127). |
| MAD | The reference averages three RGB channel scores from a NumPy/SciPy port of Larson's 2011 `MAD_index.m` linked to the compiled `ical_std.c` and `ical_stat.c` routines in column-major order. Grayscale gives 152.7177, 0, 0, 88.0737 and 113.8503 in CSV order. I04 and I06 have a zero high-quality index. |
| NIQE and BRISQUE | LIVE NIQE uses replicated boundaries and 96 × 96 then 48 × 48 blocks. BRISQUE uses zero padding. Both count positive and negative samples separately, so even small rounding errors on flat patches can affect the fit. PyIQA uses double precision on CPU. NIQE returns NaN when an image has no complete feature rows. |
| MUSIQ | Resampling differences between TensorFlow and PyTorch can affect the scores. |
| NRQM and PI | Use grayscale for standalone NRQM. PI evaluates both components on the Y channel after removing four pixels per edge. |

## Generated pairs

The four `S*.png` columns of `results_official.csv` contain independent reference runs. MATLAB source was executed in GNU Octave 11.3 with the image package 2.16.0. Native MATLAB can differ in filtering, interpolation and nearly constant regions. The original TID2013 reference cells are unchanged.

| Metrics | Source and evaluation details |
| --- | --- |
| BRISQUE | [UT LIVE](https://github.com/utlive/BRISQUE/tree/2e2a5ac04cd4b73ac0f5867de5b974581fa2d4d2/MATLAB) features on grayscale. NumPy evaluated the supplied RBF model and scaling ranges using the two LIBSVM text conversions. |
| NIQE | [UT LIVE](https://github.com/utlive/niqe/tree/d80aead297ff48b0254c39806f3a277b3ecbfc8d) model and 96 × 96 blocks. Octave adapters supplied legacy block processing and NaN handling. |
| NRQM and PI | [Ma et al.](https://github.com/chaoma99/sr-metric/tree/51218dbd5a1a5827cec9259b2fe0024b0b8702d4) feature extraction with vectorized block DCT and NumPy traversal of the released forests. Flatten SVD features in MATLAB column order. Standalone NRQM uses grayscale. [PIRM](https://github.com/roimehrez/PIRM2018/blob/d585552a22b4eb95ddcb23a6edb74a0a3a5d6fbf/utils/calc_scores.m) uses the Y channel with four pixels removed per edge for both components of PI. |
| MAD | Larson's 2011 `MAD_index.m` with compiled local statistics routines. Average the three channel scores. Pass double samples in [0, 255] to avoid saturating the uint8 lookup index at 255. |
| NLPD | [NLP_dist.m](https://www.cns.nyu.edu/~lcv/NLPyr/NLP_dist.m) on uint8 grayscale converted to double and divided by 255. |
| SSIM and MS-SSIM | [Single scale](https://github.com/chaoma99/sr-metric/blob/51218dbd5a1a5827cec9259b2fe0024b0b8702d4/ssim_index_new.m) without downsampling and [multiscale](https://ece.uwaterloo.ca/~z70wang/research/ssim/msssim.zip) on grayscale. |
| FSIM and GMSD | Use the chromatic second output of [FeatureSIM](https://www4.comp.polyu.edu.hk/~cslzhang/IQA/FSIM/Files/FeatureSIM.m) on RGB and [GMSD](https://www4.comp.polyu.edu.hk/~cslzhang/IQA/GMSD/GMSD.m) on double grayscale. |
| VIF | [UT LIVE vifvec](https://live.ece.utexas.edu/research/Quality/vifvec_release.zip) with matlabPyrTools on double grayscale. Match the capitalization of `vifsub_est_M` on case-sensitive systems. |
| ILNIQE | [PolyU model and computequality](https://www4.comp.polyu.edu.hk/~cslzhang/IQA/ILNIQE/Files/ILNIQE.zip). Octave adapters iterated complete multichannel blocks and fitted Weibull parameters by maximum likelihood. |
| Entropy and PSNR | Octave image package entropy on uint8 grayscale and scikit-image peak signal-to-noise ratio on uint8 RGB. |
| LPIPS and DISTS | Authors' Python packages `lpips==0.1.4` (AlexNet v0.1, normalized RGB) and `DISTS-pytorch==0.1` with released weights. |
| CKDN | [Authors' network](https://github.com/researchmm/CKDN/blob/5ea10a487c3cc31d296d10bf847a56d67693c275/ckdn.py) with the released checkpoint, first output, bicubic and nearest tensor resizing to short side 329, 288 × 288 center crop and ImageNet normalization. |

Blank reference cells have no verified independent run. Never copy a PyIQA measurement into a reference cell.
