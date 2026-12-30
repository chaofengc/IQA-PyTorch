"""Regression tests for the traditional MATLAB image metrics."""

import csv
from pathlib import Path

import pytest
import torch

import pyiqa
from pyiqa.matlab_utils import block_dct2, dct2d, imresize_uint8, padded_blocks
from pyiqa.matlab_utils.statistics import average_subsample, gradient_magnitude
from pyiqa.utils import imread2tensor

CALIBRATION_DIR = Path(__file__).resolve().parents[1] / 'ResultsCalibra'


@pytest.mark.parametrize('size', [5, 8])
def test_block_dct(size):
    """Test that block_dct2 matches applying dct2d to each block."""
    blocks = torch.rand(2, 5, size, size, dtype=torch.float64)
    torch.testing.assert_close(block_dct2(blocks), dct2d(blocks))


@pytest.mark.parametrize('border', [1, 2])
def test_partial_blocks_keep_matlab_grid(border):
    """Test that padded_blocks keeps partial blocks on the MATLAB grid."""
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
    """Test that gradient magnitude is per-channel with finite gradients."""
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
    """Test that even downsampling uses the expected averaging origin."""
    image = torch.arange(1.0, 10.0).reshape(1, 1, 3, 3)
    expected = torch.tensor([[[[3.0, 2.25], [3.75, 2.25]]]])
    torch.testing.assert_close(average_subsample(image, 2), expected)


def test_uint8_half_resize():
    """Test that uint8 resizing rounds half up between passes."""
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
    """Test that identical and flat inputs give the expected finite gradients."""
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


@pytest.mark.parametrize(
    'name,expected,lower_better',
    [('dss', 1, False), ('ms_gmsd', 0, True), ('ms_gmsdc', 0, True)],
)
def test_batch_gradients_and_limits(name, expected, lower_better):
    """Test that batched metrics match limits and validate input shapes."""
    metric = pyiqa.create_metric(
        name, device='cpu', as_loss=True, loss_reduction='none'
    )
    assert metric.lower_better == lower_better
    x = torch.rand(3, 3, 49, 65)
    x[0].zero_()
    y = x.clone()
    y[2] = torch.rand_like(y[2])
    x.requires_grad_()
    scores = metric(x, y)
    assert scores.shape == (3,)
    torch.testing.assert_close(scores[:2], x.new_full((2,), expected))
    scores.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[2].abs().sum() > 0
    with pytest.raises(ValueError, match='8x8'):
        metric(x[:, :, :7], y[:, :, :7])
    with pytest.raises(ValueError, match='matching'):
        metric(x, y[:, :, :-1])


def test_dss_partial_and_single_block():
    """Test that DSS handles partial and single blocks."""
    metric = pyiqa.create_metric('dss', device='cpu')
    a, b = torch.rand(2, 2, 1, 15, 13)
    scores = metric(a, b)
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores, metric(a[:, :, :8, :8], b[:, :, :8, :8]))


def test_ms_gmsd_chroma_only_difference():
    """Test that MS-GMSD and MS-GMSDc differ on chroma-only changes."""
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


@pytest.fixture(scope='module')
def matlab_scores():
    """Load the official calibration scores keyed by metric name."""
    with (CALIBRATION_DIR / 'results_official.csv').open() as file:
        scores = {}
        for row in csv.DictReader(file):
            name = row.pop('Method')
            scores[name] = row
        return scores


def _load_batch(filenames):
    def load(folder):
        return torch.stack(
            [imread2tensor(str(CALIBRATION_DIR / folder / name)) for name in filenames]
        )

    return load('dist_dir'), load('ref_dir')


@pytest.mark.calibration
@pytest.mark.network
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
def test_matlab_batch(name, matlab_scores, device):
    """Test that metric scores match the official MATLAB values."""
    files = ['I03.bmp', 'I19.bmp']
    metric = pyiqa.create_metric(name, device=device)
    score = metric(*_load_batch(files))
    assert score.device.type == device.type
    expected = torch.tensor([float(matlab_scores[name][f]) for f in files])
    atol = {'sseq': 0.01, 'diivine': 0.05}.get(name, 0.0005)
    torch.testing.assert_close(score.cpu(), expected, atol=atol, rtol=0)


@pytest.mark.calibration
def test_dss_matlab_scores(comparison_device, matlab_scores):
    """Test that DSS matches the official MATLAB scores on each device."""
    device = comparison_device
    metric = pyiqa.create_metric('dss', device=device)
    for filename, expected in matlab_scores['dss'].items():
        score = metric(*_load_batch([filename]))
        assert score.device.type == device.type
        assert score.item() == pytest.approx(float(expected), abs=1e-6), filename
