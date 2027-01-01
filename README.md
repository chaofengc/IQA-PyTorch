<div align="center">

<img width="60%" src="docs/pyiqa_logo2.png">

#### **An Image Quality Assessment (IQA) toolbox with pure python and pytorch.**
🚀 Install with `pip install pyiqa`

<a href="https://colab.research.google.com/drive/14J3KoyrjJ6R531DsdOy5Bza5xfeMODi6?usp=sharing"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="google colab logo"></a>
[![PyPI](https://img.shields.io/pypi/v/pyiqa)](https://pypi.org/project/pyiqa/)
[![Downloads](https://static.pepy.tech/badge/pyiqa)](https://pepy.tech/project/pyiqa)
[![Documentation Status](https://readthedocs.org/projects/iqa-pytorch/badge/?version=latest)](https://iqa-pytorch.readthedocs.io/en/latest/?badge=latest)
[![Awesome](https://cdn.rawgit.com/sindresorhus/awesome/d7305f38d29fed78fa85652e3a63e154dd8e8829/media/badge.svg)](https://github.com/chaofengc/Awesome-Image-Quality-Assessment)
[![Citation](https://img.shields.io/badge/Citation-bibtex-green)](https://github.com/chaofengc/IQA-PyTorch/blob/main/README.md#bookmark_tabs-citation)
[![Zhihu](https://img.shields.io/badge/zhihu-white?logo=zhihu)](https://www.zhihu.com/column/c_1565424954811846656)

</div>

<!-- [![visitors](https://hits.seeyoufarm.com/api/count/incr/badge.svg?url=https%3A%2F%2Fgithub.com%2Fchaofengc%2FIQA-PyTorch&count_bg=%2379C83D&title_bg=%23555555&icon=&icon_color=%23E7E7E7&title=visitors&edge_flat=false)](https://hits.seeyoufarm.com) -->

## :open_book: Introduction

This is a comprehensive image quality assessment (IQA) toolbox built with **pure Python and PyTorch**. We provide reimplementation of many widely used full reference (FR) and no reference (NR) metrics, **with results calibrated against official MATLAB scripts when available**. With GPU acceleration, **our implementations are much faster than their Matlab counterparts.** Please refer to the following documents for details:  

<div align="center">

📦 [Model Cards](docs/ModelCard.md)  |  🗃️ [Dataset Cards](docs/Dataset_Preparation.md) | 📚 [Documentation](https://iqa-pytorch.readthedocs.io/en/latest/) | 📈[Benchmark](https://github.com/chaofengc/IQA-PyTorch/tree/main?tab=readme-ov-file#performance-evaluation-protocol)
<br>
🤗 [Datasets Download](https://huggingface.co/datasets/chaofengc/IQA-Toolbox-Datasets/tree/main) [(HF Mirror)](https://hf-mirror.com/datasets/chaofengc/IQA-PyTorch-Datasets) | [Model Download](https://huggingface.co/chaofengc/IQA-PyTorch-Weights) [(HF Mirror)](https://hf-mirror.com/chaofengc/IQA-PyTorch-Weights)

</div>

> [!TIP]
> - If you cannot access Hugging Face, try the mirror site [hf-mirror.com](https://hf-mirror.com/) to download datasets and models.  
> - 无法访问 Hugging Face 时，可尝试使用镜像网站 [hf-mirror.com](https://hf-mirror.com/) 下载数据集和模型权重。设置环境变量`export HF_ENDPOINT=https://hf-mirror.com`。  
> - The default model cache directory is `~/.cache/torch/hub/pyiqa/`.

---

### :triangular_flag_on_post: Updates/Changelog
- 🆕**Dec, 2026**. Add training-free FR metrics `zs_iqa` (DINOv1) and `zs_iqa-clip` (CLIP) proposed in [Foundation Models Boost Low-Level Perceptual Similarity Metrics (ICASSP 2025)](https://arxiv.org/abs/2409.07650), with six feature distances. See the [official repo](https://github.com/abhijay9/ZS-IQA).
- **Dec, 2026**. Add [ScoreLens](https://arxiv.org/abs/2612.18041) (331.5M after LoRA merging) and ScoreLens-Edge-T (6.17M) for image quality and aesthetics.
- 🆕**Dec, 2026**. Add lightweight NR metrics `lar_iqa` and `lar_iqa-mlp` proposed in [LAR-IQA (ECCV 2024 AIM Workshop)](https://arxiv.org/abs/2408.17057), a dual-branch MobileNetV3 model with a KAN or MLP head. See the [official repo](https://github.com/nasimjamshidi/LAR-IQA).
- 🌟**Dec, 2026**. Add 15 traditional IQA metrics, including 12 FR metrics (`iw_ssim`, `iw_psnr`, `haarpsi`, `mdsi`, `srsim`, `vifp`, `uqi`, `psnr_hvs`, `psnr_hvsm`, `dss`, `ms_gmsd`, `ms_gmsdc`) and 3 NR metrics (`sseq`, `bliinds2`, `diivine`). See the [Model Card](docs/ModelCard.md) for details.
- ✨**Dec, 2026**. Expand calibration to 32 metrics against native MATLAB implementations across nine image pairs. Compared with [earlier PyIQA scores](https://github.com/chaofengc/IQA-PyTorch/blob/b7a2b3d92aa04ebdd7e548fb8c44c839e7913438/ResultsCalibra/calibration_summary.csv) on the same pairs, mean absolute error (MAE) fell by **99.95% for BRISQUE, 99.94% for PIQE, 98.13% for ILNIQE, 97.19% for PI, 77.60% for NIQE, and 38.88% for MAD**. See the [calibration results](ResultsCalibra/ResultsCalibra.md) and [reproduction notes](ResultsCalibra/MatlabReproduceNote.md) for details.
- 🆕**Dec, 2026**. Add FR metrics `nova` and `nova-baseline` proposed in [Non-Aligned Reference Image Quality Assessment for Novel View Synthesis (WACV 2026)](https://arxiv.org/abs/2511.08155). The reference can be a non-aligned nearby view, which suits novel view synthesis. See the [official repo](https://github.com/stootaghaj/NOVA).
- ⚡**Nov, 2026**. CPU runtime reduced by 47% for [MAD](https://github.com/chaofengc/IQA-PyTorch/pull/314), 49% for [NRQM](https://github.com/chaofengc/IQA-PyTorch/pull/315), 20% for [FSIM](https://github.com/chaofengc/IQA-PyTorch/pull/316), 21% for [VSI](https://github.com/chaofengc/IQA-PyTorch/pull/317), and 52% for [VIF](https://github.com/chaofengc/IQA-PyTorch/pull/321). Thanks to [dexhunter](https://github.com/dexhunter)!
- [**More**](docs/history_changelog.md)

---

## :zap: Quick Start

### Installation

```bash
# Install all metrics, evaluation and test dependencies
pip install pyiqa

# Also install training dependencies
pip install "pyiqa[train]"

# Install faster with uv
pip install uv
uv pip install pyiqa

# Install latest github version
pip uninstall pyiqa # if have older version installed already 
pip install git+https://github.com/chaofengc/IQA-PyTorch.git

# Install with git clone
git clone https://github.com/chaofengc/IQA-PyTorch.git
cd IQA-PyTorch
pip install -e .          # all metrics and tests
pip install -e ".[train]" # also install training dependencies
```

### Basic Usage 

Run the installed `pyiqa` command or use `python -m pyiqa.pyiqa_cmd` from a checkout.

```bash
# list all available metrics
pyiqa -ls

# inspect a metric without downloading weights
pyiqa --info lpips

# Evaluate multiple metrics on the included images
pyiqa psnr ssim entropy -t ResultsCalibra/dist_dir -r ResultsCalibra/ref_dir --batch-size 4 -o scores.json

# Load one model at a time with two image loader workers
pyiqa musiq niqe -t images/ --sequential --num-workers 2 -o scores.csv

# Compare two sets of images with DINOv2 features
pyiqa fid_dinov2 -t generated/ -r reference/ --device cpu
```

Each of `fid`, `sfid`, and `fid_dinov2` returns one score for the two folders.
Their image counts can differ. If the same command also requests a paired
metric such as `psnr`, both folders must contain the same relative image paths,
including extensions and subdirectories. The CLI reports missing and extra paths
before loading models. Two explicitly specified files can have different names.

#### Batching and output

Image metrics share decoded inputs by default. Use `--sequential` to load one
metric at a time when model memory is limited. This reads the images again for
each metric. Use `--device` to select a device such as `cpu`, `cuda`, or `mps`.

- `--batch-size` defaults to 1 for image metrics. Within each batch, the loader
  groups matching shapes without resizing or padding and restores sorted path
  order in the results. Use 1 for metrics that only support single images.
- `--num-workers` defaults to 0 for image metrics, which decodes images in the
  main process. FID and Inception Score keep their own loader defaults unless
  you explicitly set these options.
- `--verbose` prints per-image scores. `--output` always saves individual scores
  and summaries. JSON contains an `images` list and a `summary` object. CSV uses
  `metric,target,reference,statistic,value` columns with separate summary rows.
  Non-finite scores appear as JSON `null` or empty CSV values. Folder metrics
  only produce summary values.

### Advanced Usage with Codes

#### Test metrics 

```python
import pyiqa
import torch

# inspect defaults and find batched losses without loading models
print(pyiqa.get_metric_info('lpips'))
print(pyiqa.list_models(metric_mode='NR', differentiable=True, supports_batch=True))
print(pyiqa.list_models(input_type='folder_pair'))

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# create metric with default setting
iqa_metric = pyiqa.create_metric('lpips', device=device)

# check if lower better or higher better
print(iqa_metric.lower_better)

# example for iqa score inference
# Tensor inputs, img_tensor_x/y: (N, 3, H, W), RGB, 0 ~ 1
score_fr = iqa_metric(img_tensor_x, img_tensor_y)

# img path as inputs.
score_fr = iqa_metric('./ResultsCalibra/dist_dir/I03.bmp', './ResultsCalibra/ref_dir/I03.bmp')

# For FID metric, use directory or precomputed statistics as inputs
# refer to clean-fid for more details: https://github.com/GaParmar/clean-fid
fid_metric = pyiqa.create_metric('fid')
score = fid_metric('./ResultsCalibra/dist_dir/', './ResultsCalibra/ref_dir')
score = fid_metric('./ResultsCalibra/dist_dir/', dataset_name="FFHQ", dataset_res=1024, dataset_split="trainval70k")
```

#### Use as loss functions

Gradients are disabled by default. Set `as_loss=True` for metrics that support
target-image gradients. Check the [metric reference](docs/metric_reference.md)
for batch support, size constraints and score direction before choosing a loss.
```python
lpips_loss = pyiqa.create_metric('lpips', device=device, as_loss=True)

ssim_loss = pyiqa.create_metric('ssimc', device=device, as_loss=True)
loss = 1 - ssim_loss(img_tensor_x, img_tensor_y)   # ssim is not lower better
```

A scalar `loss_weight` scales the result after `loss_reduction`. For example, `loss_weight=0.5` halves both the loss and its gradients.

For scores shaped `(N,)` or `(N, 1)`, pass a tensor of `N` weights on the same
device as the scores. The default weighted mean divides the sum of weighted scores
by the sum of weights. Use `loss_reduction='none'` to keep each weighted score.

#### Use custom settings and weights 

We also provide a flexible way to use custom settings and weights in case you want to retrain or fine-tune the models. 

```python
iqa_metric = pyiqa.create_metric('topiq_nr', device=device, **custom_opts)

# Note that if you train the model with this package, the weights will be saved in weight_dict['params']. Otherwise, please set weight_keys=None.
iqa_metric.load_weights('path/to/weights.pth', weight_keys='params')
```

#### Example test script

The demo uses the same evaluator. Its `--save_file` option preserves the original
headerless filename and score CSV for one image metric. Use `--output` for the
structured formats above.

```bash
# example for FR metric with dirs
python inference_iqa.py -m lpips -t ./ResultsCalibra/dist_dir -r ./ResultsCalibra/ref_dir

# example for NR metric with single image
python inference_iqa.py -m brisque -t ./ResultsCalibra/dist_dir/I03.bmp
```

#### Candidate-pool gMAD-style testing

`pyiqa-gmad` is a standalone candidate-pool helper that uses two non-reference
metrics to find pairs where one metric gives similar scores while the other
metric differs. See the [gMAD documentation](docs/gmad.rst) for input formats,
score direction, output interpretation, and limitations. It is not a
replacement for the official gMAD evaluation protocol.

```bash
pyiqa-gmad ./candidate_images \
  --metric-a musiq \
  --metric-b brisque \
  --tie-tolerance 0.1 \
  --device cuda \
  --output gmad_results.json
```

The directory is searched recursively. Scores are standardized within the
candidate pool, with `lower_better` metrics sign-corrected before comparison.
The tie tolerance is measured in standardized-score units. Results contain one
most-differentiating pair for each direction, or `null` if no pair meets the
tie constraint. Install pyiqa with `pip install -e .` to register the command.

To reuse precomputed scores, provide a CSV with an `image` column and one
column for each metric. Relative image paths are resolved from the CSV's
directory by default; use `--image-root` to choose a different root.

```csv
image,musiq,brisque
images/sample1.png,62.4,28.1
images/sample2.png,48.7,39.5
```

```bash
pyiqa-gmad --scores-csv scores.csv \
  --metric-a musiq \
  --metric-b brisque \
  --tie-tolerance 0.1
```

For metric names not known to pyiqa, specify score direction with
`--direction-a lower|higher` and `--direction-b lower|higher`. Known pyiqa
metric directions are inferred automatically.

#### Easy load of popular datasets

We offer an easy way to load popular IQA datasets through the configuration file `pyiqa/default_dataset_configs.yml`. The specified datasets will automatically download from the [huggingface IQA-PyTorch-Dataset](https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets). See example code below:
```python 
from pyiqa import get_dataset_info, load_dataset

# list all available datasets
print(get_dataset_info().keys())

# load dataset with default options and official split
dataset = load_dataset('koniq10k', data_root='./datasets', force_download=False, split_index='official_split', phase='test')
print(f'Loaded dataset, len={len(dataset)}, {dataset[0].keys()}')
print(dataset[0]['img'].shape)

# split_ratio: train/test/val
dataset = load_dataset('csiq', data_root='./datasets', force_download=False, split_index=1, split_ratio='622', phase='test')
print(f'Loaded dataset, len={len(dataset)}, {dataset[0].keys()}')
print(dataset[0]['img'].shape)

# or use dataset options
dataset_opts = {
  'split_index': 1,
  'split_ratio': '622',
  'phase': 'test',
  'augment': {
      'resize': 256,
      'center_crop': 224,
  }
}
dataset = load_dataset('csiq', data_root='./datasets', force_download=False, dataset_opts=dataset_opts)
print(f'Loaded dataset, len={len(dataset)}, {dataset[0].keys()}')
print(dataset[0]['img'].shape)
```
**Please refer to [Dataset Cards](docs/Dataset_Preparation.md) for more details about the `dataset_opts`.**


## :1st_place_medal: Benchmark Performances and Model Zoo

### Results Calibration

Please refer to the [results calibration](./ResultsCalibra/ResultsCalibra.md) to verify the correctness of the python implementations compared with official scripts in matlab or python.

### Running tests

From a checkout, run `pip install -e ".[dev]"`. Run `pre-commit install` to enable
Ruff linting and formatting on staged Python files in your development environment.

| Command | Coverage | When CI runs it |
| --- | --- | --- |
| `make lint test_fast` | Ruff and offline regression tests | Pull requests, main pushes and every other test run |
| `make test_integration` | Selected pretrained metrics, gradients and accelerator comparisons | Nightly at 03:27 UTC |
| `make test_cal` | Official and MATLAB reference scores, updates `ResultsCalibra/calibration_summary.csv` | Version tags matching `v*` |
| `make test_all` | All tests, including large models and external datasets | Local only |

Before publishing a release, select **Tests → Run workflow → calibration** in
GitHub Actions. The workflow uploads the calibration summary. You can also
select **integration** to run the nightly checks manually.

The default runner uses CPU. To include nightly CUDA or MPS comparisons, set the
repository variable `IQA_GPU_RUNNER` to a trusted Linux or macOS runner label with
Python, accelerator-enabled PyTorch and torchvision installed. Accelerator checks
skip on CPU. Use pytest markers `slow`, `network`, `dataset`, `gpu` and
`calibration` to select specific groups locally.

### ⏬ Download Benchmark Datasets

For convenience, we upload all related datasets to [huggingface IQA-Toolbox-Dataset](https://huggingface.co/datasets/chaofengc/IQA-Toolbox-Datasets), and corresponding meta information files to [huggingface IQA-Toolbox-Dataset-metainfo](https://huggingface.co/datasets/chaofengc/IQA-Toolbox-Datasets-metainfo). 
Here are example codes to download them from huggingface:

>[!CAUTION]
> we only collect the datasets for academic, research, and educational purposes. It is important for the users to adhere to the usage guidelines, licensing terms, and conditions set forth by the original creators or owners of each dataset.

```python
import os
from huggingface_hub import snapshot_download

save_dir = './datasets'
os.makedirs(save_dir, exist_ok=True)

filename = "koniq10k.tgz"
snapshot_download("chaofengc/IQA-Toolbox-Datasets", repo_type="dataset", local_dir=save_dir, allow_patterns=filename, local_dir_use_symlinks=False)

os.system(f"tar -xzvf {save_dir}/{filename} -C {save_dir}")
```

Download meta information from Huggingface with `git clone` or update with `git pull`:
```
cd ./datasets
git clone https://huggingface.co/datasets/chaofengc/IQA-Toolbox-Datasets-metainfo meta_info

cd ./datasets/meta_info
git pull
```

Examples to specific dataset options can be found in `./pyiqa/default_dataset_configs.yml`. Details of the dataloader interface and meta information files can be found in [Dataset Preparation](docs/Dataset_Preparation.md)

### Performance Evaluation Protocol

**We use official models for evaluation if available.** Otherwise, we use the following settings to train and evaluate different models for simplicity and consistency:

| Metric Type   | Train     | Test                                       | Results                                                  | 
| ------------- | --------- | ------------------------------------------ | -------------------------------------------------------- |
| FR            | KADID-10k | CSIQ, LIVE, TID2008, TID2013               | [FR benchmark](tests/FR_benchmark_results.csv)   |
| NR            | KonIQ-10k | LIVEC, KonIQ-10k (official split), TID2013, SPAQ | [NR benchmark](tests/NR_benchmark_results.csv)   |
| Aesthetic IQA | AVA       | AVA (official split)                       | [IAA benchmark](tests/IAA_benchmark_results.csv) |
| Face IQA | [CGFIQA](https://github.com/DSL-FIQA/DSL-FIQA) | CGFIQA (official split)                    | [Face IQA benchmark](tests/Face_benchmark_results.csv) |
| Efficiency | CPU/GPU Time, GPU Memory | Average on $1080\times800$ image inputs | [Efficiency benchmark](tests/Efficiency_benchmark.csv) |

Results are calculated with:
- **PLCC without any correction**. Although test time value correction is common in IQA papers, we want to use the original value in our benchmark.
- **Full image single input.** We **do not** use multi-patch testing unless necessary.

Basically, we use the largest existing datasets for training, and cross dataset evaluation performance for fair comparison. The following models do not provide official weights, and are retrained by our scripts:

| Metric Type   | Reproduced Models |
| ------------- | ----------------------------- |
| FR            | `wadiqam_fr`  |
| NR            | `cnniqa`, `dbcnn`, `hyperiqa`, `metaiqa`, `wadiqam_nr` |
| Aesthetic IQA | `nima`, `nima-vgg16-ava`      |

>[!NOTE]
>- Due to optimized training process, performance of some retrained approaches may be different with original paper.
>- Results of all **retrained models by ours** are normalized to [0, 1] and change to higher better for convenience.
>- Results of KonIQ-10k, AVA are both tested with official split.
>- NIMA is only applicable to AVA dataset now. We use `inception_resnet_v2` for default `nima`.
>- MUSIQ is not included in the IAA benchmark because we do not have train/split information of the official model.

### Benchmark Performance with Provided Script

If a metric returns NaN for an image, the script excludes only that image and its MOS label from the correlations. Other images in the same batch still count.

Here is an example script to get performance benchmark on different datasets:
```bash
# NOTE: this script will test ALL specified metrics on ALL specified datasets
# Test default metrics on default datasets
python benchmark_results.py -m psnr ssim -d csiq tid2013 tid2008

# Test with your own options
python benchmark_results.py -m psnr --data_opt options/example_benchmark_data_opts.yml

python benchmark_results.py --metric_opt options/example_benchmark_metric_opts.yml tid2013 tid2008

python benchmark_results.py --metric_opt options/example_benchmark_metric_opts.yml --data_opt options/example_benchmark_data_opts.yml
```

## :hammer_and_wrench: Train

Run `pip install "pyiqa[train]"` or `pip install -e ".[train]"` from a
checkout. This adds TensorBoard and Weights & Biases. W&B logging only starts
when a project is configured.

### Example Train Script

Example to train DBCNN on LIVEChallenge dataset
```bash
# train for single experiment
python pyiqa/train.py -opt options/train/DBCNN/train_DBCNN.yml

# train N splits for small datasets
python pyiqa/train_nsplits.py -opt options/train/DBCNN/train_DBCNN.yml
```

Example for distributed training
```bash
torchrun --nproc_per_node=2 --master_port=4321 pyiqa/train.py -opt options/train/CLIPIQA/train_CLIPIQA_koniq10k.yml --launcher pytorch
```

## :electric_plug: Plugin Authoring (Experimental)

You can add custom datasets/architectures/models/losses/metrics from an external package via Python entry points.

### 1) Add entry points in your plugin `pyproject.toml`

```toml
[project]
name = "my-pyiqa-plugin"
version = "0.1.0"
dependencies = ["pyiqa>=0.1"]

[project.entry-points."pyiqa.models"]
my_models = "my_pyiqa_plugin.register:register_models"

[project.entry-points."pyiqa.archs"]
my_archs = "my_pyiqa_plugin.register:register_archs"

[project.entry-points."pyiqa.datasets"]
my_datasets = "my_pyiqa_plugin.register:register_datasets"

[project.entry-points."pyiqa.losses"]
my_losses = "my_pyiqa_plugin.register:register_losses"

[project.entry-points."pyiqa.metrics"]
my_metrics = "my_pyiqa_plugin.register:register_metrics"
```

### 2) Minimal registration function

```python
# my_pyiqa_plugin/register.py
from pyiqa.utils.registry import MODEL_REGISTRY


def register_models():
  from .my_model import MyModel

  # Registers with key "MyModel" by default.
  MODEL_REGISTRY.register(MyModel)
```

After installing your plugin package, PyIQA will discover and load these entry points lazily when a registry is queried.

## :beers: Contribution

Any contributions to this repository are greatly appreciated. Please follow the [contribution instructions](docs/Instruction.md) for contribution guidance.

## :scroll: License

PyIQA is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). The [NTU S-Lab License](THIRD_PARTY_NOTICES.md#ntu-s-lab) applies to the relevant components. See [third-party notices](THIRD_PARTY_NOTICES.md) for the [OpenAI CLIP MIT License](THIRD_PARTY_NOTICES.md#openai-clip) and other licence terms.

## :bookmark_tabs: Citation

If you find our codes helpful to your research, please consider to use the following citation:

```bib
@misc{pyiqa,
  title={{IQA-PyTorch}: PyTorch Toolbox for Image Quality Assessment},
  author={Chaofeng Chen and Jiadi Mo},
  year={2022},
  howpublished = "[Online]. Available: \url{https://github.com/chaofengc/IQA-PyTorch}"
}
```

Please also consider to cite our works on image quality assessment if it is useful to you:
```bib
@article{chen2024topiq,
  author={Chen, Chaofeng and Mo, Jiadi and Hou, Jingwen and Wu, Haoning and Liao, Liang and Sun, Wenxiu and Yan, Qiong and Lin, Weisi},
  title={TOPIQ: A Top-Down Approach From Semantics to Distortions for Image Quality Assessment}, 
  journal={IEEE Transactions on Image Processing}, 
  year={2024},
  volume={33},
  pages={2404-2418},
  doi={10.1109/TIP.2024.3378466}
}
``` 
```bib
@article{wu2024qalign,
  title={Q-Align: Teaching LMMs for Visual Scoring via Discrete Text-Defined Levels},
  author={Wu, Haoning and Zhang, Zicheng and Zhang, Weixia and Chen, Chaofeng and Li, Chunyi and Liao, Liang and Wang, Annan and Zhang, Erli and Sun, Wenxiu and Yan, Qiong and Min, Xiongkuo and Zhai, Guangtai and Lin, Weisi},
  journal={International Conference on Machine Learning (ICML)},
  year={2024},
  institution={Nanyang Technological University and Shanghai Jiao Tong University and Sensetime Research},
  note={Equal Contribution by Wu, Haoning and Zhang, Zicheng. Project Lead by Wu, Haoning. Corresponding Authors: Zhai, Guangtai and Lin, Weisi.}
}
```

## :heart: Acknowledgement

The code architecture is borrowed from [BasicSR](https://github.com/xinntao/BasicSR). Several implementations are taken from: [IQA-optimization](https://github.com/dingkeyan93/IQA-optimization), [Image-Quality-Assessment-Toolbox](https://github.com/RyanXingQL/Image-Quality-Assessment-Toolbox), [piq](https://github.com/photosynthesis-team/piq), [piqa](https://github.com/francois-rozet/piqa), [clean-fid](https://github.com/GaParmar/clean-fid)

We also thanks the following public repositories: [MUSIQ](https://github.com/google-research/google-research/tree/master/musiq), [DBCNN](https://github.com/zwx8981/DBCNN-PyTorch), [NIMA](https://github.com/kentsyx/Neural-IMage-Assessment), [HyperIQA](https://github.com/SSL92/hyperIQA), [CNNIQA](https://github.com/lidq92/CNNIQA), [WaDIQaM](https://github.com/lidq92/WaDIQaM), [PieAPP](https://github.com/prashnani/PerceptualImageError), [paq2piq](https://github.com/baidut/paq2piq), [MANIQA](https://github.com/IIGROUP/MANIQA) , [MetaIQA](https://github.com/zhuhancheng/MetaIQA)

## :e-mail: Contact

If you have any questions, please email `chaofenghust@gmail.com`
