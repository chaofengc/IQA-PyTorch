# Dataset preparation

Check the original owner's license and usage terms before downloading images. The collection is intended for academic, research and educational use.

## Load a dataset

Inspect the available configurations and expected paths without downloading any files.

```python
import pyiqa

print(sorted(pyiqa.get_dataset_info()))
print(pyiqa.get_dataset_info('csiq'))
```

The following example can download metadata and the CSIQ image archive. To reuse local files, place `CSIQ/dst_imgs`, `CSIQ/src_imgs` and `meta_info/meta_info_CSIQDataset.csv` under the same `data_root`. The loader checks for the target directory before downloading images. If it already exists, check that it contains the files named in the metadata.

```python
import pyiqa

dataset = pyiqa.load_dataset('csiq', data_root='./datasets', phase='test')
sample = dataset[0]
psnr = pyiqa.create_metric('psnr', device='cpu')
score = psnr(sample['img'].unsqueeze(0), sample['ref_img'].unsqueeze(0))
print(sample['img_path'], score.item(), sample['mos_label'].item())
```

The sample contains unbatched images. The last value is a subjective label, which can use a different scale and direction from the predicted score. For CSIQ the default configuration uses all rows. See the split instructions below to select a subset.

## Supported Datasets

The following datasets can be loaded after downloading and arranging their
files as expected by the corresponding configuration (see the example
[benchmark options](https://github.com/chaofengc/IQA-PyTorch/blob/main/options/example_benchmark_data_opts.yml)):

| FR Dataset | Description | NR Dataset       | Description        |
| ---------- | ----------- | ---------------- | ------------------ |
| PIPAL      | *2AFC*      | FLIVE(PaQ-2-PiQ) | *Tech & Aesthetic* |
| BAPPS      | *2AFC*      | SPAQ             | *Mobile*           |
| PieAPP     | *2AFC*      | AVA              | *Aesthetic*        |
| KADID-10k  |             | KonIQ-10k(++)    |                    |
| LIVEM      |             | LIVEChallenge    |                    |
| LIVE       |             | [PIQ2023](https://github.com/DXOMARK-Research/PIQ2023)| Portrait dataset   |
| TID2013    |             | [GFIQA](http://database.mmsp-kn.de/gfiqa-20k-database.html)| Face IQA Dataset   |
| TID2008    |             |                  |                    |
| CSIQ       |             |                  |                    |

Please see more details at [Awesome Image Quality Assessment](https://github.com/chaofengc/Awesome-Image-Quality-Assessment)

## Resources

For manual preparation, use the following resources.
- [Image archives](https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets/tree/main) and [metadata](https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets-metainfo)
- [**Waterloo Bayesian IQA project**](http://ivc.uwaterloo.ca/research/bayesianIQA/). [ [IQA-Dataset](https://github.com/icbcbicc/IQA-Dataset) | [download links](http://ivc.uwaterloo.ca/database/IQADataset) ]

## Interface of Dataloader

General FR and NR dataset interfaces are implemented in
`pyiqa/data/general_fr_dataset.py` and `pyiqa/data/general_nr_dataset.py`. The
main options include:

- `opt` contains all dataset options, including
    - `dataroot_target`: target/distorted image directory.
    - `dataroot_ref` (optional): reference image directory for FR datasets.
    - `meta_info_file`: metadata file with relative image paths, MOS/DMOS labels,
      and any dataset-specific fields.
    - `augment` (optional): data augmentation settings, such as `hflip` or
      `random_crop`; paired FR images receive consistent geometric transforms.
    - `split_file` (optional): pickle file defining train/validation/test
      indices. When omitted, split metadata or the complete dataset is used.
    - `split_index` (optional): split name or index selected from the metadata
      or split file.
    - `phase` selects `train`, `val` or `test`.

### Prepare metadata

The general adapters read comma-separated files with a header row. Column order matters. Put the target filename and label first for NR data. For FR data, put the reference filename before those two columns. Paths are relative to the configured image directories.

An NR file with a named split can look like this.

```text
image,mos,official_split
100.bmp,32.56,train
101.bmp,41.20,test
```

An FR file with a numbered split can look like this.

```text
reference,target,dmos,ratio802_seed123_split_01
I01.bmp,I01_01_1.bmp,5.51,train
I02.bmp,I02_01_1.bmp,3.14,test
```

### Select a split

With the general adapters, `phase='test'` alone leaves all rows in place when no split is configured. Check the CSV header and the dataset defaults before reporting a test score.

- For a named column, pass `split_index='official_split', phase='test'` to keep rows marked `test`.
- For a numbered column, `split_index=1, split_ratio='802', phase='test'` selects the test rows of `ratio802_seed123_split_01`. The digits refer to train, validation and test in that order. The loader selects an existing column and does not generate a new split.

### Using separate split file

You may also use `split_file` to specify split membership. The pickle file
contains a mapping from a one-based split index to zero-based metadata row
indices. Empty lists represent unused phases:

```python
split_file = {
    1: {
        'train': [0, 1, 2],
        'val': [],
        'test': [3, 4],
    },
}
```

Example split files for common public datasets are generated by scripts in
the repository's [`scripts/`](https://github.com/chaofengc/IQA-PyTorch/tree/main/scripts/) directory.

## Specific Datasets and Dataloader

Some datasets use different label formats or directory layouts and therefore
have dedicated adapters:

- LIVE Challenge: related work often excludes the first seven samples.
- AVA: aesthetic-rating labels and splits.
- PieAPP: pairwise preference labels.
- BAPPS: pairwise perceptual judgments.

## Test Dataloader

Use `pytest tests/test_datasets_general.py` to check dataset loading. Dataset
tests may require local data and should be configured with the paths described
in `options/`.
