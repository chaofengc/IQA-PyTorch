"""Dataset loading smoke tests driven by the default dataset configs."""

from itertools import islice
from pathlib import Path

import pytest
import torch
import yaml

from pyiqa import load_dataset
from pyiqa.data import build_dataloader, build_dataset

pytestmark = [pytest.mark.dataset, pytest.mark.slow]

CONFIG = Path(__file__).resolve().parents[1] / 'pyiqa/default_dataset_configs.yml'
with CONFIG.open() as file:
    DATASETS = yaml.safe_load(file)


@pytest.mark.parametrize(
    'name',
    [
        name
        for name, opts in DATASETS.items()
        if Path(opts['dataroot_target']).exists()
        and Path(opts['meta_info_file']).exists()
    ],
)
def test_datasets_loading(name):
    """Test that configured datasets yield batches of fixed-size images."""
    opts = {
        **DATASETS[name],
        'name': 'test',
        'augment': {'resize': [224, 224]},
        'batch_size_per_gpu': 32,
        'num_worker_per_gpu': 8,
        'phase': 'train',
    }
    loader = build_dataloader(build_dataset(opts), opts)
    for batch in islice(loader, 10):
        image_keys = batch.keys() & {'img', 'ref_img', 'distA_img', 'distB_img'}
        assert image_keys, f'No image tensors in {name}'
        for key in image_keys:
            assert batch[key].shape[1:] == (3, 224, 224), key


@pytest.mark.parametrize(
    'name',
    [name for name, opts in DATASETS.items() if opts['type'] == 'GeneralFRDataset'],
)
@pytest.mark.network
def test_fr_datasets_loading(name):
    """Test that FR datasets pair distinct distortions with the same reference."""
    dataset = load_dataset(name)
    i, j = (-1, -2) if name == 'live' else (0, 1)
    first, second = dataset[i], dataset[j]
    assert not torch.allclose(first['img'], second['img'])
    torch.testing.assert_close(
        first['ref_img'], second['ref_img'], rtol=1e-5, atol=1e-8
    )
