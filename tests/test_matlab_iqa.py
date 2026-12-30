"""Regression tests for the traditional MATLAB image metrics."""

import csv
from pathlib import Path

import pytest
import torch

import pyiqa
from pyiqa.matlab_utils import block_dct2, dct2d, imresize_uint8, padded_blocks
from pyiqa.matlab_utils.statistics import average_subsample, gradient_magnitude
from pyiqa.utils import imread2tensor


@pytest.mark.parametrize('size', [5, 8])
def test_block_dct(size):
    blocks = torch.rand(2, 5, size, size, dtype=torch.float64)
    torch.testing.assert_close(block_dct2(blocks), dct2d(blocks))


@pytest.mark.parametrize('border', [1, 2])
def test_partial_blocks_keep_matlab_grid(border):
    # BLIINDS-II and NRQM share the 3x3 grid with different halo widths.
    x = torch.arange(1.0, 21.0).reshape(1, 1, 4, 5)
    blocks = padded_blocks(x, 3, border)
    assert blocks.shape == (1, 4, 3 + 2 * border, 3 + 2 * border)
    torch.testing.assert_close(
        blocks[0, 0, border:-border, border:-border], x[0, 0, :3, :3]
    )
    torch.testing.assert_close(
        blocks[0, -1, border:-border, border:-border],
        torch.tensor([[19.0, 20.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    )


@pytest.mark.parametrize('prewitt', [True, False])
def test_gradient_channels_and_zero_derivative(prewitt):
    x = torch.rand(2, 3, 8, 9)
    x[:, 0].zero_()
    x.requires_grad_()
    actual = gradient_magnitude(x, prewitt=prewitt)
    expected = torch.cat(
        [gradient_magnitude(c, prewitt=prewitt) for c in x.split(1, 1)], 1
    )
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_even_averaging_origin():
    image = torch.arange(1.0, 10.0).reshape(1, 1, 3, 3)
    expected = torch.tensor([[[[3.0, 2.25], [3.75, 2.25]]]])
    torch.testing.assert_close(average_subsample(image, 2), expected)


def test_uint8_half_resize():
    # Each separable pass must round half up and saturate before the next.
    image = torch.arange(256.0).reshape(1, 1, 16, 16)
    result = imresize_uint8(image, scale=0.5)
    assert result.shape == (1, 1, 8, 8)
    assert result.equal(result.round())
    assert result[0, 0, 3, 3] == 111


@pytest.mark.parametrize(
    'name,expected',
    [
        ('iw_ssim', 1),
        ('iw_psnr', 1000),
        ('haarpsi', 1),
        ('mdsi', 0),
        ('srsim', 1),
        ('vifp', 1),
        ('uqi', 1),
        ('psnr_hvs', 100000),
        ('psnr_hvsm', 100000),
    ],
)
def test_identical_and_flat_inputs(name, expected):
    metric = pyiqa.create_metric(
        name, as_loss=True, loss_reduction='none', device='cpu'
    )
    x = torch.rand(2, 3, 181, 193)
    x[1].zero_()
    x.requires_grad_()
    score = metric(x, x.detach())
    torch.testing.assert_close(score, x.new_full((2,), expected), atol=2e-5, rtol=1e-5)
    score.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.calibration
@pytest.mark.parametrize(
    'name',
    [
        'iw_ssim',
        'iw_psnr',
        'haarpsi',
        'mdsi',
        'srsim',
        'vifp',
        'uqi',
        'psnr_hvs',
        'psnr_hvsm',
        'sseq',
        'bliinds2',
        'diivine',
    ],
)
def test_matlab_batch(name):
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    root = Path(__file__).resolve().parents[1] / 'ResultsCalibra'
    with (root / 'results_official.csv').open() as file:
        row = next(r for r in csv.DictReader(file) if r['Method'] == name)
    files = ['I03.bmp', 'I19.bmp']
    dist, ref = [
        torch.stack([imread2tensor(str(root / folder / f)) for f in files])
        for folder in ('dist_dir', 'ref_dir')
    ]
    score = pyiqa.create_metric(name, device=device)(dist, ref)
    assert score.device.type == device
    expected = torch.tensor([float(row[f]) for f in files])
    atol = {'sseq': 0.01, 'diivine': 0.05}.get(name, 0.0005)
    torch.testing.assert_close(score.cpu(), expected, atol=atol, rtol=0)
