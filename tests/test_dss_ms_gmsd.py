"""Regression and input checks for DSS and the two multi-scale GMSD modes."""

import csv
from pathlib import Path

import pytest
import torch

import pyiqa
from pyiqa.utils import imread2tensor

NAMES = ('dss', 'ms_gmsd', 'ms_gmsdc')


@pytest.mark.parametrize('name', NAMES)
def test_batch_gradients_and_limits(name):
    metric = pyiqa.create_metric(
        name, device='cpu', as_loss=True, loss_reduction='none'
    )
    assert metric.lower_better == (name != 'dss')
    x = torch.rand(3, 3, 49, 65)
    x[0].zero_()
    y = x.clone()
    y[2] = torch.rand_like(y[2])
    x.requires_grad_()
    scores = metric(x, y)
    assert scores.shape == (3,)
    torch.testing.assert_close(scores[:2], x.new_full((2,), float(name == 'dss')))
    scores.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[2].abs().sum() > 0
    with pytest.raises(ValueError, match='8x8'):
        metric(x[:, :, :7], y[:, :, :7])
    with pytest.raises(ValueError, match='matching'):
        metric(x, y[:, :, :-1])


def test_dss_partial_and_single_block():
    metric = pyiqa.create_metric('dss', device='cpu')
    a, b = torch.rand(2, 2, 1, 15, 13)
    scores = metric(a, b)
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores, metric(a[:, :, :8, :8], b[:, :, :8, :8]))


def test_chroma_only_difference():
    gray = pyiqa.create_metric('ms_gmsd', device='cpu')
    color = pyiqa.create_metric('ms_gmsdc', device='cpu')
    x = torch.zeros(1, 3, 31, 32)
    y = torch.zeros_like(x)
    x[:, 0] = 0.587
    y[:, 1] = 0.299
    assert gray(x, y).item() < 1e-6
    assert color(x, y).item() > 0.1
    assert gray(x[:, :1], y[:, :1]).item() > 0
    with pytest.raises(ValueError, match='RGB'):
        color(x[:, :1], y[:, :1])


@pytest.mark.calibration
@pytest.mark.parametrize(
    'device',
    [
        'cpu',
        pytest.param(
            'mps',
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason='MPS unavailable'
            ),
        ),
    ],
)
def test_dss_matlab_scores(device):
    root = Path(__file__).resolve().parents[1] / 'ResultsCalibra'
    with (root / 'results_official.csv').open() as file:
        reader = csv.DictReader(file)
        filenames = reader.fieldnames[1:]
        reference = next(row for row in reader if row['Method'] == 'dss')
    metric = pyiqa.create_metric('dss', device=device)
    for filename in filenames:
        pair = [
            imread2tensor(str(root / folder / filename)).unsqueeze(0)
            for folder in ('dist_dir', 'ref_dir')
        ]
        score = metric(*pair)
        assert score.device.type == device
        assert score.item() == pytest.approx(float(reference[filename]), abs=1e-6), (
            filename
        )
