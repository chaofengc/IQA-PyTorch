# Reproducing reference scores

See [Results calibration](./ResultsCalibra.md) for the image pairs, scores and test commands.

## Native MATLAB references

All nine pairs were evaluated with MATLAB R2026b Update 4 on Apple silicon, with Image Processing Toolbox and Statistics and Machine Learning Toolbox. The 19 metrics below account for 171 scores in [results_official.csv](./results_official.csv). The CSV stores the full precision of the exported measurements. Only the [summary](./calibration_summary.csv) rounds to four decimals.

Read each image with `imread`. Use the distorted image for no-reference metrics. For grayscale inputs, apply `rgb2gray` to uint8 RGB before conversion to double. Run packages with conflicting function names such as `computequality` on separate MATLAB paths.

| Metrics | Source and evaluation details |
| --- | --- |
| `brisque_matlab`, `niqe_matlab`, `piqe` | Run the Image Processing Toolbox functions `brisque`, `niqe` and `piqe` with default settings on the distorted uint8 RGB image. PIQE repeats the final row and column to complete 16 × 16 blocks. |
| CW-SSIM | In MATLAB, call [cwssim_index](https://www.mathworks.com/matlabcentral/mlc-downloads/downloads/submissions/43017/versions/1/download/zip) with matlabPyrTools and arguments `double(rgb2gray(ref)), double(rgb2gray(dist)), 4, 8, 0, 0`. |
| VSI | Run the [authors’ MATLAB implementation](https://cslinzhang.github.io/home/IQA/VSI/VSI.htm) on the original uint8 RGB pair. |
| BRISQUE | [UT LIVE](https://github.com/utlive/BRISQUE/tree/2e2a5ac04cd4b73ac0f5867de5b974581fa2d4d2/MATLAB) ran `brisquescore.m` with the supplied `allrange` and `allmodel`. Build LIBSVM 3.25 `svm-scale` and `svm-predict` for macOS in place of the Windows executables. |
| NIQE | [UT LIVE](https://github.com/utlive/niqe/tree/d80aead297ff48b0254c39806f3a277b3ecbfc8d) `computequality` with `modelparameters.mat`, 96 × 96 blocks, zero overlap and replicated boundaries. |
| NRQM and PI | [Ma et al.](https://github.com/chaoma99/sr-metric/tree/51218dbd5a1a5827cec9259b2fe0024b0b8702d4) `feature_all` and `regRF_predict` with the three forests and linear weights in `model.mat`. Rebuild the prediction MEX with `mxREAL` in place of the integer complexity flag. Pass RGB to standalone NRQM for internal grayscale conversion. [PIRM](https://github.com/roimehrez/PIRM2018/blob/d585552a22b4eb95ddcb23a6edb74a0a3a5d6fbf/utils/calc_scores.m) uses the Y channel with four pixels removed per edge for both components of PI, computed as `(10 - NRQM + NIQE) / 2`. |
| MAD | Larson's 2011 `MAD_index.m` with compiled local statistics routines. Average the three channel scores. Pass double samples in [0, 255] to avoid saturating the uint8 lookup index at 255. |
| NLPD | [NLP_dist.m](https://www.cns.nyu.edu/~lcv/NLPyr/NLP_dist.m) on uint8 grayscale converted to double and divided by 255. |
| SSIM and MS-SSIM | [Single scale](https://github.com/chaoma99/sr-metric/blob/51218dbd5a1a5827cec9259b2fe0024b0b8702d4/ssim_index_new.m) without downsampling and [multiscale](https://ece.uwaterloo.ca/~z70wang/research/ssim/msssim.zip) on grayscale. |
| FSIM and GMSD | Use the chromatic second output of [FeatureSIM](https://www4.comp.polyu.edu.hk/~cslzhang/IQA/FSIM/Files/FeatureSIM.m) on RGB and [GMSD](https://www4.comp.polyu.edu.hk/~cslzhang/IQA/GMSD/GMSD.m) on double grayscale. |
| VIF | [UT LIVE vifvec](https://live.ece.utexas.edu/research/Quality/vifvec_release.zip) with matlabPyrTools on double grayscale. Match the capitalization of `vifsub_est_M` on case-sensitive systems. |
| ILNIQE | [PolyU model and computequality](https://www4.comp.polyu.edu.hk/~cslzhang/IQA/ILNIQE/Files/ILNIQE.zip). Disable parallel processing and call `computequality(dist, v{1}, v{2}, v{4}, v{3})` with `v = templateModel`. Resize the uint8 RGB input before converting to double. |
| Entropy and PSNR | Use MATLAB `entropy(rgb2gray(dist))` and `psnr(dist, ref)` on uint8 images. |
## Local normalization in BRISQUE and NIQE

LIVE BRISQUE uses zero-padded `filter2`. LIVE NIQE uses `imfilter` with replicated boundaries. The toolbox variants use Gaussian smoothing with replicated boundaries and count zero samples on the nonnegative side of the asymmetric distribution. LIVE excludes zeros from both sides. Small differences in the local mean can change these counts on nearly constant patches.

The separable coefficients in [func_util.py](../pyiqa/archs/func_util.py) can be reproduced with the following MATLAB commands. Keep the order of summation and export each coefficient with `%.17g`. The internal toolbox function is version-specific.

```matlab
h = fspecial('gaussian', 7, 7/6);
h = h / sum(sum(h));
[U,S,V] = svd(rot90(h, 2), 'econ');
filter2_col = abs(U(:,1)) * sqrt(S(1,1));
filter2_row = abs(V(:,1)) * sqrt(S(1,1));
impulse = zeros(250);
impulse(100,100) = 1;
a = imfilter(impulse, h, 'replicate');
imfilter_taps = a(97:103,100) / sqrt(a(100,100));
imgaussfilt_taps = images.internal.createGaussianKernel(7/6, 7);
```

## ILNIQE on I19

To isolate numerical differences, compare the resized uint8 RGB image, opponent channels, gradient magnitudes and the 36 × 468 feature matrix before PCA. Keep the original column-major block order. In the MATLAB implementation, save `im` after resizing, `GMO1`, `GMO2` and `GMO3` at each scale, and `feat` before projection.

On the CPU calibration run, all resized samples and first-scale opponent channels matched MATLAB exactly. The maximum first-scale gradient magnitude difference was below 3 × 10⁻¹². Near-zero gradients affect the Weibull fits because they enter the log-likelihood. The following checks substitute MATLAB intermediates into PyIQA for diagnosis only.

| Input to PyIQA | I19 score |
| --- | ---: |
| Original image | 56.685381 |
| MATLAB opponent gradient magnitudes at both scales, with PyIQA fitting the Weibull parameters | 56.579013 |
| MATLAB feature matrix, with PyIQA computing PCA and block distances | 56.587779 |
| Native MATLAB end-to-end reference | 56.587779 |

## MAD on S481x321.png

Call `[index, map] = MAD_index(ref, dist)` separately on each double channel. To inspect the local statistics, capture standard deviation, skewness and kurtosis from both `ical_stat` calls for each scale and orientation inside the two-output path of `lo_index`. Requesting a third output from `MAD_index` selects a different path that skips accumulation of the low-quality map.

| Channel | MATLAB HI | MATLAB LO | MATLAB MAD | PyIQA MAD (CPU) |
| --- | ---: | ---: | ---: | ---: |
| Red | 168.186167 | 0.848417 | 13.574889 | 13.574873 |
| Green | 228.856501 | 0.857383 | 15.165019 | 15.164998 |
| Blue | 250.214664 | 0.848004 | 15.534945 | 15.534935 |

The Gabor filters zero the bin at MATLAB index `round(n/2 + 1)` on each axis. For this image the zero-based row and column are (161, 241). After `fftshift` this bin lands at (0, 0), suppressing the constant component. Using (160, 240) instead raised the mean absolute error in the low-quality map from 0.00000112 to 0.0266.

## Other references

The LPIPS and DISTS reference scores for the generated images come from the authors' Python packages with released weights. LPIPS used `lpips==0.1.4` with AlexNet v0.1 and normalized RGB inputs. DISTS used `DISTS-pytorch==0.1`.

Blank reference cells have no verified independent run. Never copy a PyIQA measurement into a reference cell.
