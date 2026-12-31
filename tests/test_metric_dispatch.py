"""Keep input routing consistent across the API, CLI and evaluation scripts."""

import csv
import sys
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

import benchmark_results
import pyiqa
from pyiqa import gmad_test, pyiqa_cmd
from pyiqa.default_model_configs import DEFAULT_CONFIGS
from pyiqa.models import inference_model


@pytest.mark.parametrize(
    'source,alias,input_type',
    [
        ('entropy', 'confidence', 'image'),
        ('psnr', 'fidelity', 'image_pair'),
        ('clipscore', 'caption_similarity', 'image_text'),
        ('fgresq_pair', 'preference', 'comparison'),
        ('inception_score', 'collection', 'folder'),
        ('fid_dinov2', 'distribution_distance', 'folder_pair'),
    ],
)
def test_alias_dispatch(monkeypatch, source, alias, input_type):
    """A name containing 'fid' must not affect the calling convention."""
    monkeypatch.setitem(DEFAULT_CONFIGS, alias, DEFAULT_CONFIGS[source])
    net = torch.nn.Identity()
    net.forward = Mock()
    monkeypatch.setattr(inference_model, 'build_network', lambda opts: net)
    metric = pyiqa.create_metric(alias, device='cpu')
    assert metric.input_type == pyiqa.get_metric_info(alias)['input_type'] == input_type
    device = torch.device('cpu')
    if input_type == 'folder_pair':
        metric('generated', 'originals')
        net.forward.assert_called_once_with('generated', 'originals', device=device)
        net.forward.reset_mock()
        metric('generated', dataset_name='FFHQ')
        net.forward.assert_called_once_with(
            'generated', None, dataset_name='FFHQ', device=device
        )
    elif input_type == 'folder':
        metric('generated', splits=3)
        net.forward.assert_called_once_with('generated', device=device, splits=3)
    else:
        target = torch.rand(1, 3, 16, 16)
        ref = torch.rand_like(target)
        options = {'caption_list': ['sample']} if input_type == 'image_text' else {}
        metric(target, ref, **options)
        args = (
            (target, ref) if input_type in ('image_pair', 'comparison') else (target,)
        )
        net.forward.assert_called_once_with(*args, **options)


def test_cli_mixed_aliases_and_sequential_pairing(tmp_path, monkeypatch):
    """Only paired metrics should decode and report reference paths."""
    for alias, source in [('fidelity', 'psnr'), ('confidence', 'entropy')]:
        monkeypatch.setitem(DEFAULT_CONFIGS, alias, DEFAULT_CONFIGS[source])
    for folder in ('a', 'b'):
        (tmp_path / folder).mkdir()
        Image.new('RGB', (16, 16)).save(tmp_path / folder / 'image.png')
    output = tmp_path / 'scores.csv'
    for sequential in ([], ['--sequential']):
        pyiqa_cmd.main(
            [
                'confidence',
                'fidelity',
                '-t',
                str(tmp_path / 'a'),
                '-r',
                str(tmp_path / 'b'),
                '--device',
                'cpu',
                '-o',
                str(output),
                *sequential,
            ]
        )
        with output.open(newline='') as file:
            rows = {
                row['metric']: row
                for row in csv.DictReader(file)
                if row['statistic'] == 'image'
            }
        assert rows['confidence']['reference'] == ''
        assert rows['fidelity']['reference'] == str(tmp_path / 'b' / 'image.png')
        assert float(rows['fidelity']['value']) == pytest.approx(80.0)


@pytest.mark.parametrize('name', ['clipscore', 'inception_score', 'fid', 'fgresq_pair'])
def test_image_evaluation_rejects_special_inputs_before_loading(
    name, monkeypatch, tmp_path
):
    factory = Mock(side_effect=AssertionError('Unexpected model construction'))
    monkeypatch.setattr(gmad_test, 'create_metric', factory)
    monkeypatch.setattr(benchmark_results, 'create_metric', factory)
    with pytest.raises(ValueError, match=name):
        gmad_test.run_gmad(image_dir=tmp_path, metric_a='entropy', metric_b=name)
    output = tmp_path / 'benchmark.csv'
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'benchmark_results.py',
            '-m',
            'entropy',
            name,
            '-d',
            'csiq',
            '--save_result_path',
            str(output),
        ],
    )
    with pytest.raises(SystemExit, match='2'):
        benchmark_results.main()
    factory.assert_not_called()
    assert not output.exists()
