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
        with pytest.raises(SystemExit, match='2'):
            pyiqa_cmd.main()
        metrics['psnr'].assert_not_called()
        metrics['fid'].assert_not_called()
    else:
        pyiqa_cmd.main()
        metrics['fid'].assert_called_once_with(
            str(target), str(ref), mode='clean', verbose=False
        )
        if extra_metric:
            assert metrics['niqe'].call_count == 2


@pytest.mark.parametrize('demo', [False, True])
def test_mismatched_relative_paths(folders, monkeypatch, capsys, demo):
    import inference_iqa

    target, ref = folders
    (ref / 'nested').mkdir()
    (ref / 'a.png').rename(ref / 'nested/a.png')
    entry = inference_iqa if demo else pyiqa_cmd
    metric = Mock(metric_mode='FR')
    monkeypatch.setattr(entry, 'create_metric', Mock(return_value=metric))
    args = ['inference_iqa.py', '-m'] if demo else ['pyiqa']
    monkeypatch.setattr(sys, 'argv', args + ['psnr', '-t', str(target), '-r', str(ref)])
    with pytest.raises(SystemExit, match='2'):
        entry.main()
    error = capsys.readouterr().err
    assert 'Missing references (1): a.png' in error
    assert 'Extra references (1): nested/a.png' in error
    metric.assert_not_called()


def test_nested_pairs_with_repeated_names(folders, monkeypatch):
    target, ref = folders
    for folder in folders:
        (folder / 'nested').mkdir()
        (folder / 'nested/a.png').touch()
    metric = Mock(metric_mode='FR')
    metric.return_value.item.return_value = 1.0
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', Mock(return_value=metric))
    monkeypatch.setattr(
        sys, 'argv', ['pyiqa', 'psnr', '-t', str(target), '-r', str(ref)]
    )
    pyiqa_cmd.main()
    assert [call.args for call in metric.call_args_list] == [
        (str(target / name), str(ref / name))
        for name in ('a.png', 'b.png', 'nested/a.png')
    ]


@pytest.mark.parametrize('flag', ['--devcie', '--dev'])
def test_invalid_flag_before_loading(flag, monkeypatch, capsys):
    factory = Mock()
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', factory)
    monkeypatch.setattr(sys, 'argv', ['pyiqa', 'niqe', '-t', 'x', flag, 'cpu'])
    with pytest.raises(SystemExit, match='2'):
        pyiqa_cmd.main()
    assert flag in capsys.readouterr().err
    factory.assert_not_called()


@pytest.mark.parametrize(
    'args, message',
    [
        (['psnr'], '--target'),
        (['psnr', '-t', 'img.png'], 'requires --ref'),
        (['niqe', '-t', '.'], 'No images found'),
    ],
)
def test_invalid_inputs_before_loading(args, message, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    factory = Mock()
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', factory)
    monkeypatch.setattr(sys, 'argv', ['pyiqa', *args])
    with pytest.raises(SystemExit, match='2'):
        pyiqa_cmd.main()
    assert message in capsys.readouterr().err
    factory.assert_not_called()
