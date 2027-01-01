# Model Cards for IQA-PyTorch

See the [generated metric reference](metric_reference.md) for score ranges,
input requirements, gradient support and batching for each configuration.

## General FR/NR Methods

List all model names with:
```
import pyiqa
print(pyiqa.list_models())
```

| FR Method                | Model names                                                            | Description                                                | Score Direction  |
| ------------------------ | ---------------------------------------------------------------------- | ---------------------------------------------------------- | ---------------- |
| JLD                      | `jld`, `jld_fast`                                                      | [JLD](https://arxiv.org/abs/2610.05967): DINOv2-S/14 block-1 features through a fitted 64-direction lens. `jld_fast` drops the final-CLS term and stops after block 1. Native resolution, center-cropped to a multiple of 14; images must be at least 14x14 | Lower is better  |
| NOVA                     | `nova`, `nova-baseline`                                                | [NOVA](https://arxiv.org/abs/2511.08155): DINOv2-B/14 + merged LoRA, cosine distance of mean-pooled tokens at 518x518. Reference may be a **non-aligned** nearby view (e.g. for novel view synthesis). `nova` is fine-tuned on real NVS artifacts (recommended); `nova-baseline` reproduces the paper | Lower is better  |
| ZS-IQA                   | `zs_iqa`, `zs_iqa-clip`                                                | [ZS-IQA](https://arxiv.org/abs/2409.07650): training-free distance between the token features of all blocks of DINO ViT-B/16 (`zs_iqa`, recommended) or CLIP ViT-B/32 (`zs_iqa-clip`), over 224x224 sliding windows at native resolution. Choose the distance with `distance='l2'`[default], `'cos'`, `'skld'`, `'jsd'`, `'wsd'` or `'swd'` | Lower is better  |
| DMM                      | `dmm`                                                     | Published in [TMM](https://ieeexplore.ieee.org/abstract/document/10886996) | Higher is better |
| TOPIQ                    | `topiq_fr`, `topiq_fr-pipal`                                           | Proposed in [this paper](https://arxiv.org/abs/2308.03060) | Higher is better |
| AHIQ                     | `ahiq`                                                                 |                                                            | Higher is better |
| PieAPP                   | `pieapp`                                                               |                                                            | Lower is better  |
| LPIPS                    | `lpips`, `lpips-vgg`, `stlpips`, `stlpips-vgg`, `lpips+`, `lpips-vgg+` |                                                            | Lower is better  |
| DISTS                    | `dists`                                                                |                                                            | Lower is better  |
| WaDIQaM                  | `wadiqam_fr`                                                           |                                                            | Higher is better |
| CKDN<sup>[1](#fn1)</sup> | `ckdn`                                                                 |                                                            | Higher is better |
| FSIM                     | `fsim`                                                                 |                                                            | Higher is better |
| SSIM                     | `ssim`, `ssimc`                                                        | Gray input (y channel), color input                        | Higher is better |
| MS-SSIM                  | `ms_ssim`                                                              |                                                            | Higher is better |
| CW-SSIM                  | `cw_ssim`                                                              |                                                            | Higher is better |
| PSNR                     | `psnr`, `psnry`                                                        | Color input, gray input (y channel)                        | Higher is better |
| VIF                      | `vif`                                                                  |                                                            | Higher is better |
| VIFp                     | `vifp`                                                                 | Pixel-domain VIF, minimum side 41 px                       | Higher is better |
| IW-SSIM                  | `iw_ssim`                                                              | Information-weighted SSIM, minimum side 176 px             | Higher is better |
| IW-PSNR                  | `iw_psnr`                                                              | Information-weighted PSNR, minimum side 176 px             | Higher is better |
| HaarPSI                  | `haarpsi`                                                              | Haar wavelet similarity with optional subsampling          | Higher is better |
| MDSI                     | `mdsi`                                                                 | Mean deviation similarity, default sum model               | Lower is better  |
| SR-SIM                   | `srsim`                                                                | Spectral residual similarity, minimum side 16 px           | Higher is better |
| UQI                      | `uqi`                                                                  | Universal quality index, 8 × 8 windows                     | Higher is better |
| PSNR-HVS                 | `psnr_hvs`                                                             | DCT contrast sensitivity weighting                         | Higher is better |
| PSNR-HVS-M               | `psnr_hvsm`                                                            | PSNR-HVS with contrast masking                             | Higher is better |
| DSS                      | `dss`                                                                  | DCT subband similarity, complete 8 × 8 blocks              | Higher is better |
| MS-GMSD                  | `ms_gmsd`                                                              | Four scales, luminance only, minimum side 8 px             | Lower is better  |
| MS-GMSDc                 | `ms_gmsdc`                                                             | Four scales with chroma, RGB only, minimum side 8 px       | Lower is better  |
| GMSD                     | `gmsd`                                                                 |                                                            | Lower is better  |
| NLPD                     | `nlpd`                                                                 |                                                            | Lower is better  |
| VSI                      | `vsi`                                                                  |                                                            | Higher is better |
| MAD                      | `mad`                                                                  |                                                            | Lower is better  |


| NR Method                    | Model names                                                                                                         | Description                                                                                  | Score Direction  |
|------------------------------|---------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------- | ---------------- |
| [ScoreLens](https://github.com/Ray2627/ScoreLens) | `scorelens`, `scorelens_iaa` | [ScoreLens](https://arxiv.org/abs/2612.18041) (331.5M after LoRA merging) supports IAA and no-reference IQA. Images are resized dynamically within a pixel budget of 230,400 to 524,288. | Higher is better |
| [ScoreLens-Edge-T](https://github.com/Ray2627/ScoreLens) | `scorelens_edge_t`, `scorelens_edge_t_iaa` | A 6.17M model distilled from ScoreLens. Requires PE-Core support in `timm`. Both variants use KonIQ for quality and AVA for aesthetics by default. | Higher is better |
| Q-Align                      | `qalign` (with quality[default], aesthetic options)                                                                 | Large vision-language models                                                                 | Higher is better |
| Q-ReAlign                    | `qrealign` (=`qrealign-mini` by default), `qrealign-lite`, `qrealign-pro`                                            | Modern Q-Align on a Qwen3.5-VL backbone (Mini 0.8B / Lite 4B / Pro 9B), score in `[0, 1]`, `quality`[default]/`aesthetic` tasks. Requires `transformers>=5.0` | Higher is better |
| LAR-IQA                      | `lar_iqa`, `lar_iqa-mlp`                                                                                            | [LAR-IQA](https://arxiv.org/abs/2408.17057): two MobileNetV3-Large branches (384x384 resize and 1280x1280 center crop, zero-padded if smaller), trained on UHD-IQA. KAN head by default | Higher is better |
| QualiCLIP(+)                 | `qualiclip`, `qualiclip+`, `qualiclip+-clive`, `qualiclip+-flive`, `qualiclip+-spaq`                                | [QualiCLIP(+)](https://arxiv.org/abs/2403.11176) with different datasets, `koniq` by default | Higher is better |
| MACLIP                       | `maclip`                                                                                                            | CLIP based method | Higher is better |
| LIQE                         | `liqe`, `liqe_mix`                                                                                                  | CLIP based method                                                                            | Higher is better |
| ARNIQA                       | `arniqa`, `arniqa-live`, `arniqa-csiq`, `arniqa-tid`, `arniqa-kadid`, `arniqa-clive`, `arniqa-flive`, `arniqa-spaq` | [ARNIQA](https://arxiv.org/abs/2310.14918) with different datasets, `koniq` by default       | Higher is better |
| TOPIQ                        | `topiq_nr`, `topiq_nr-flive`, `topiq_nr-spaq`                                                                       | [TOPIQ](https://arxiv.org/abs/2308.03060) with different datasets, `koniq` by default        | Higher is better |
| TReS                         | `tres`, `tres-flive`                                                                                                | TReS with different datasets, `koniq` by default                                             | Higher is better |
| FID                          | `fid`                                                                                                               | Statistic distance between two datasets                                                      | Lower is better  |
| CLIPIQA(+)                   | `clipiqa`, `clipiqa+`, `clipiqa+_vitL14_512`,`clipiqa+_rn50_512`                                                    | CLIPIQA(+) with different backbone, RN50 by default                                          | Higher is better |
| FGResQ                       | `fgresq`, `fgresq_pair`                                                                                             | `fgresq` gives single-image quality; `fgresq_pair` takes two images and returns `(quality0, quality1, rank, rank_prob)` | Higher is better |
| MANIQA                       | `maniqa`, `maniqa-kadid`, `maniqa-pipal`                                                                            | MUSIQ with different datasets, `koniq` by default                                            | Higher is better |
| MUSIQ                        | `musiq`, `musiq-spaq`, `musiq-paq2piq`, `musiq-ava`                                                                 | MUSIQ with different datasets, `koniq` by default                                            | Higher is better |
| DBCNN                        | `dbcnn`                                                                                                             |                                                                                              | Higher is better |
| PaQ-2-PiQ                    | `paq2piq`                                                                                                           |                                                                                              | Higher is better |
| HyperIQA                     | `hyperiqa`                                                                                                          |                                                                                              | Higher is better |
| MetaIQA                      | `metaiqa`                                                                                                           |                                                                                              | Higher is better |
| NIMA                         | `nima`, `nima-vgg16-ava`                                                                                            | Aesthetic metric trained with AVA dataset                                                    | Higher is better |
| WaDIQaM                      | `wadiqam_nr`                                                                                                        |                                                                                              | Higher is better |
| CNNIQA                       | `cnniqa`                                                                                                            |                                                                                              | Higher is better |
| NRQM(Ma)<sup>[2](#fn2)</sup> | `nrqm`                                                                                                              | No backward                                                                                  | Higher is better |
| PI(Perceptual Index)         | `pi`                                                                                                                | No backward                                                                                  | Lower is better  |
| BRISQUE                      | `brisque`, `brisque_matlab`                                                                                         | Approximate gradients through rounding                                                       | Lower is better  |
| ILNIQE                       | `ilniqe`                                                                                                            | Input gradients can be large                                                                 | Lower is better  |
| NIQE                         | `niqe`, `niqe_matlab`                                                                                               | Input gradients supported for valid patches                                                  | Lower is better  |
| SSEQ                         | `sseq`                                                                                                               | Spatial and spectral entropy, no backward                                                    | Lower is better  |
| BLIINDS-II                   | `bliinds2`                                                                                                           | DCT statistics, discrete prediction, no backward                                             | Lower is better  |
| DIIVINE                      | `diivine`                                                                                                            | Steerable pyramid and distortion-specific regression, no backward                            | Lower is better  |
| PIQE                         | `piqe`                                                                                                              | No backward                                                                                  | Lower is better  |
<!-- </tr>
</table> -->

<a name="fn1">[1]</a> This method use distorted image as reference. Please refer to the paper for details.<br>
<a name="fn2">[2]</a> Currently, only naive random forest regression is implemented and **does not** support backward.

## IQA Methods for Specific Tasks

| Task           | Method          | Description                                                                                                                                                                 | Score Direction  |
| -------------- | --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| Color IQA      | `msswd`         | Perceptual color difference metric MS-SWD, ECCV2024, [Arxiv](http://arxiv.org/abs/2407.10181), [Github](https://github.com/real-hjq/MS-SWD)                                 | Lower is better  |
| Face IQA       | `topiq_nr-face` | TOPIQ model trained with face IQA dataset (GFIQA)                                                                                                                           | Higher is better |
| Underwater IQA | `uranker`       | A ranking-based underwater image quality assessment (UIQA) method, AAAI2023, [Arxiv](https://arxiv.org/abs/2208.06857), [Github](https://github.com/RQ-Wu/UnderwaterRanker) | Higher is better |

## Metric Output Score Range
**Note: `~` means that the corresponding numeric bound is typical value and not mathematically guaranteed**

You can now access the **rough** output range of each metric like this:
```
metric = pyiqa.create_metric('lpips')
print(metric.score_range)
```
