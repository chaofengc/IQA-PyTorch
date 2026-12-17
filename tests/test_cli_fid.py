"""Check folder dispatch without downloading feature extractors."""

import sys
from unittest.mock import Mock

import pytest

from pyiqa import pyiqa_cmd


@pytest.fixture
def folders(tmp_path):
    target, ref = tmp_path / 'target', tmp_path / 'ref'
    target.mkdir()
    ref.mkdir()
    for folder in (target, ref):
        for name in ('a.png', 'b.png'):
            (folder / name).touch()
    return target, ref


@pytest.mark.parametrize('name', ['fid', 'sfid', 'fid_dinov2'])
def test_fid_runs_once_per_folder_pair(name, folders, monkeypatch, capsys):
    target, ref = folders
    metric = Mock(metric_mode='NR', return_value=2.5)
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', Mock(return_value=metric))
    args = ['pyiqa', name, '-t', str(target), '-r', str(ref)]
    monkeypatch.setattr(sys, 'argv', args + ['--fid_mode', 'legacy_pytorch', '-v'])
    pyiqa_cmd.main()
    metric.assert_called_once_with(
        str(target), str(ref), mode='legacy_pytorch', verbose=True
    )
    assert f"'{name}': 2.5" in capsys.readouterr().out


@pytest.mark.parametrize('extra_metric', [None, 'niqe', 'psnr'])
def test_fid_with_different_folder_sizes(extra_metric, folders, monkeypatch):
    target, ref = folders
    (ref / 'extra.png').touch()
    metrics = {'fid': Mock(return_value=2.5)}
    if extra_metric:
        mode = 'FR' if extra_metric == 'psnr' else 'NR'
        metrics[extra_metric] = Mock(metric_mode=mode)
        metrics[extra_metric].return_value.item.return_value = 1.0
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', lambda name, device: metrics[name])
    monkeypatch.setattr(
        sys, 'argv', ['pyiqa', *metrics, '-t', str(target), '-r', str(ref)]
    )
    if extra_metric == 'psnr':
        with pytest.raises(AssertionError, match='Number of images'):
            pyiqa_cmd.main()
        metrics['psnr'].assert_not_called()
    else:
        pyiqa_cmd.main()
        metrics['fid'].assert_called_once_with(
            str(target), str(ref), mode='clean', verbose=False
        )
        if extra_metric:
            assert metrics['niqe'].call_count == 2
