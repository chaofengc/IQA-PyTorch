import fnmatch
from pathlib import Path

import pandas as pd
from PIL import Image
import pytest

from tests import test_efficiency as benchmark


@pytest.mark.parametrize(
    ('device', 'expected'),
    [
        ('cpu', {'psnr'}),
        ('cuda:0', {'psnr', 'compare2score', 'maclip', 'qalign', 'qalign_4bit', 'qalign_8bit'}),
    ],
)
def test_benchmark_prepares_images_and_excludes_models(device, expected, tmp_path, monkeypatch):
    files = []
    for index, size in enumerate([(65, 79), (96, 64)]):
        path = tmp_path / f'{index}.png'
        Image.new('RGB', size, (12, 34, 56)).save(path)
        files.append(str(path))

    names = ['psnr', 'sfid', 'compare2score', 'maclip', 'qalign', 'qalign_4bit', 'qalign_8bit']
    monkeypatch.setattr(benchmark, 'scandir_images', lambda _: files)
    monkeypatch.setattr(
        benchmark.pyiqa,
        'list_models',
        lambda exclude_filters: [
            name for name in names
            if not any(fnmatch.fnmatch(name, pattern) for pattern in exclude_filters)
        ],
    )
    monkeypatch.setattr(
        benchmark.pd, 'read_csv',
        lambda *args, **kwargs: pd.DataFrame({'cuda_v100': [1.0]}, index=['psnr']),
    )
    monkeypatch.setattr(pd.DataFrame, 'to_csv', lambda *args, **kwargs: None)
    monkeypatch.setattr(benchmark.torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(benchmark.torch.cuda, 'reset_peak_memory_stats', lambda device: None)
    monkeypatch.setattr(benchmark.torch.cuda, 'max_memory_allocated', lambda device: 0)
    monkeypatch.setattr(benchmark.torch.cuda, 'empty_cache', lambda: None)

    seen = {}

    def create_metric(name, device):
        def metric(target, ref):
            assert target == ref
            with Image.open(target) as image:
                seen.setdefault(name, []).append((image.size, image.getpixel((0, 0))))
            prepared_paths.append(Path(target))
        return metric

    prepared_paths = []
    monkeypatch.setattr(benchmark.pyiqa, 'create_metric', create_metric)
    benchmark.time_benchmark(device)

    assert set(seen) == expected
    for samples in seen.values():
        assert samples == [((64, 64), (12, 34, 56)), ((96, 64), (12, 34, 56))]
    assert all(not path.exists() for path in prepared_paths)


def test_prepare_benchmark_images_rejects_small_inputs(tmp_path):
    path = tmp_path / 'small.png'
    Image.new('RGB', (31, 64)).save(path)
    with pytest.raises(ValueError, match='smaller than 32 pixels'):
        benchmark.prepare_benchmark_images([str(path), str(path)], tmp_path)
