"""Offline end-to-end tests for the installed and demo inference commands."""

import csv
import json
import sys
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

import inference_iqa
from pyiqa import cli_inference, pyiqa_cmd


@pytest.fixture
def inputs(tmp_path):
    """Create target and reference folders with mixed image shapes."""
    target, ref = tmp_path / 'input', tmp_path / 'reference'
    target.mkdir()
    ref.mkdir()
    for i, size in enumerate([(24, 24), (22, 26), (24, 24), (24, 24)]):
        Image.new('RGB', size, (20 * (i + 1), 0, 0)).save(target / f'{i}.png')
        Image.new('RGB', size).save(ref / f'{i}.png')
    return ['-t', str(target), '-r', str(ref), '--device', 'cpu']


def test_mixed_shapes_share_decodes_and_preserve_order(inputs, tmp_path, monkeypatch):
    """Test that batched mixed-shape inputs match the unbatched results."""
    output = tmp_path / 'scores.json'
    args = ['psnr', 'ssim', 'entropy', *inputs, '-o', str(output)]
    pyiqa_cmd.main(args)
    expected = json.loads(output.read_text())
    read = Mock(wraps=cli_inference.imread2tensor)
    monkeypatch.setattr(cli_inference, 'imread2tensor', read)
    pyiqa_cmd.main([*args, '--batch-size', '3'])
    assert read.call_count == 8
    result = json.loads(output.read_text())
    assert len(result['images']) == 4
    for i, row in enumerate(result['images']):
        assert row['target'].endswith(f'/{i}.png')
        assert row['reference'].endswith(f'/{i}.png')
        assert row['scores'] == pytest.approx(expected['images'][i]['scores'], abs=1e-5)
    assert result['summary'] == pytest.approx(expected['summary'], abs=1e-5)


def test_sequential_csv(inputs, tmp_path, monkeypatch):
    """Test that sequential mode writes per-image and mean rows to CSV."""
    path = tmp_path / 'scores.csv'
    read = Mock(wraps=cli_inference.imread2tensor)
    monkeypatch.setattr(cli_inference, 'imread2tensor', read)
    pyiqa_cmd.main(['psnr', 'entropy', *inputs, '--sequential', '-o', str(path)])
    assert read.call_count == 12
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 10
    for name in ('psnr', 'entropy'):
        images = [r for r in rows if r['metric'] == name and r['statistic'] == 'image']
        assert len(images) == 4
        assert all(bool(r['reference']) == (name == 'psnr') for r in images)
        mean = next(r for r in rows if r['metric'] == name and r['statistic'] == 'mean')
        assert float(mean['value']) == pytest.approx(
            sum(float(r['value']) for r in images) / 4
        )


def test_folder_metrics_json(inputs, tmp_path, monkeypatch):
    """Test that folder metrics are summarized in the JSON output."""
    path = tmp_path / 'scores.json'
    models = {
        'fid': Mock(return_value=2.5),
        'inception_score': Mock(
            return_value={'inception_score_mean': 3.0, 'inception_score_std': 0.2}
        ),
    }
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', lambda name, device: models[name])
    pyiqa_cmd.main(
        [*models, *inputs, '--batch-size', '3', '--num-workers', '1', '-o', str(path)]
    )
    result = json.loads(path.read_text())
    assert result == {
        'images': [],
        'summary': {
            'fid': 2.5,
            'inception_score': models['inception_score'].return_value,
        },
    }
    for model in models.values():
        assert model.call_count == 1
        assert model.call_args.kwargs['batch_size'] == 3
        assert model.call_args.kwargs['num_workers'] == 1


def test_demo_legacy_csv(inputs, tmp_path, monkeypatch):
    """Test that the demo script writes the legacy two-column CSV."""
    path = tmp_path / 'legacy.csv'
    monkeypatch.setattr(
        sys, 'argv', ['inference_iqa.py', *inputs, '--save_file', str(path)]
    )
    inference_iqa.main()
    with path.open() as file:
        rows = list(csv.reader(file))
    assert [r[0] for r in rows] == [f'{i}.png' for i in range(4)]
    assert all(len(r) == 2 and float(r[1]) > 0 for r in rows)


def test_invalid_batch_output_is_not_broadcast(inputs, tmp_path, monkeypatch, capsys):
    """Test that a single scalar output is not broadcast across a batch."""
    path = tmp_path / 'bad.json'
    model = Mock(metric_mode='FR', return_value=torch.tensor(1.0))
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', Mock(return_value=model))
    with pytest.raises(SystemExit, match='2'):
        pyiqa_cmd.main(['psnr', *inputs, '--batch-size', '4', '-o', str(path)])
    assert 'one scalar per image' in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize(
    'option,value',
    [('--batch-size', '0'), ('--num-workers', '-1'), ('-o', 'scores.txt')],
)
def test_invalid_options(inputs, option, value):
    """Test that invalid CLI option values exit with status 2."""
    with pytest.raises(SystemExit, match='2'):
        pyiqa_cmd.main(['psnr', *inputs, option, value])


def test_nonfinite_scores_remain_visible(inputs, tmp_path, monkeypatch):
    """Test that NaN scores are emitted as JSON null."""
    model = Mock(metric_mode='NR', return_value=torch.tensor(float('nan')))
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', Mock(return_value=model))
    path = tmp_path / 'scores.json'
    pyiqa_cmd.main(['entropy', *inputs, '-o', str(path)])
    result = json.loads(path.read_text())
    assert result['summary']['entropy'] is None
    assert all(r['scores']['entropy'] is None for r in result['images'])


@pytest.mark.parametrize(
    'args, hint',
    [
        (['clipscore'], 'caption_list'),
        (['fgresq_pair'], 'Python API'),
        (['topiq_nr-face', '--batch-size', '2'], '--batch-size 1'),
        (['qalign', '--batch_size', '4'], '--batch-size 1'),
    ],
)
def test_unsupported_capabilities_fail_before_loading(
    inputs, args, hint, monkeypatch, capsys
):
    """Validate all requested metrics before loading even the first one."""
    factory = Mock(side_effect=AssertionError('Unexpected model construction'))
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', factory)
    with pytest.raises(SystemExit, match='2'):
        pyiqa_cmd.main(['fid', 'psnr', *args, *inputs])
    message = capsys.readouterr().err
    assert args[0] in message and hint in message
    factory.assert_not_called()
