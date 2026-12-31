"""Keep public capability queries, real metric behavior and the catalog aligned."""

import json
from unittest.mock import Mock

import pytest
import torch

import pyiqa
from pyiqa import api_helpers, pyiqa_cmd
from pyiqa.default_model_configs import DEFAULT_CONFIGS
from pyiqa.metric_info import INPUT_TYPES
from scripts.generate_metric_reference import OUTPUT, SECTIONS, render


def test_info_is_weight_free_and_independent(monkeypatch):
    """Test that metric info is returned without constructing models."""
    factory = Mock(side_effect=AssertionError('Unexpected model construction'))
    monkeypatch.setattr(api_helpers, 'InferenceModel', factory)
    assert set(pyiqa.list_models()) == set(DEFAULT_CONFIGS)
    for name, config in DEFAULT_CONFIGS.items():
        info = pyiqa.get_metric_info(name)
        assert info['name'] == name
        assert info['architecture'] == config['metric_opts']['type']
        assert info['metric_mode'] == config['metric_mode']
        assert info['score_range'] == config['score_range']
        assert info['lower_better'] == config.get('lower_better', False)
        assert info['input_type'] in INPUT_TYPES
        json.dumps(info, allow_nan=False)
    pyiqa.get_metric_info('lpips')['metric_opts']['net'] = 'modified'
    assert pyiqa.get_metric_info('lpips')['metric_opts']['net'] == 'alex'
    factory.assert_not_called()


def test_capability_filters_combine_with_legacy_arguments():
    """Test that capability filters combine with legacy list_models args."""
    assert pyiqa.list_models(
        'FR', ['psnr*', 'entropy'], 'psnr_*', differentiable=True, supports_batch=True
    ) == ['psnr', 'psnry']
    assert pyiqa.list_models(input_type='folder_pair') == ['fid', 'fid_dinov2', 'sfid']
    assert pyiqa.list_models(input_type='comparison') == ['fgresq_pair']
    assert pyiqa.list_models(input_type='image_text') == ['clipscore']
    single = pyiqa.list_models('NR', supports_batch=False, differentiable=False)
    assert {'topiq_nr-face', 'qalign', 'compare2score'} <= set(single)
    assert 'fid' not in single
    assert 'topiq_nr' not in single
    assert 'topiq_nr' in pyiqa.list_models(input_type='image', differentiable=True)
    assert 'entropy' in pyiqa.list_models(input_type='image', differentiable=False)


def test_unreviewed_architecture_is_not_in_boolean_filters(monkeypatch):
    """Test that unreviewed architectures are excluded from boolean filters."""
    monkeypatch.setitem(
        DEFAULT_CONFIGS,
        'example',
        {'metric_mode': 'NR', 'metric_opts': {'type': 'Example'}},
    )
    assert 'example' in pyiqa.list_models()
    for key in ('differentiable', 'supports_batch'):
        assert pyiqa.get_metric_info('example')[key] is None
        for flag in (True, False):
            assert 'example' not in pyiqa.list_models(**{key: flag})


@pytest.mark.parametrize('name,side', [('psnr', 1), ('ssim', 11), ('ms_ssim', 161)])
def test_minimum_size_batch_and_gradients(name, side):
    """Test that minimum sizes, batching and gradients hold for basic metrics."""
    info = pyiqa.get_metric_info(name)
    assert info['min_size'] == side
    assert info['differentiable'] and info['supports_batch']
    metric = pyiqa.create_metric(
        name, device='cpu', as_loss=True, loss_reduction='none'
    )
    assert metric.lower_better == info['lower_better']
    assert metric.score_range == info['score_range']
    x = torch.linspace(0.1, 0.8, 2 * side**2).reshape(2, 1, side, side).requires_grad_()
    scores = metric(x, x.detach() + 0.05)
    assert scores.numel() == 2
    (grad,) = torch.autograd.grad(scores.sum(), x)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_cli_info_is_json_without_loading(monkeypatch, capsys):
    """Test that CLI --info prints JSON without loading a model."""
    factory = Mock(side_effect=AssertionError('Unexpected model construction'))
    monkeypatch.setattr(pyiqa_cmd, 'create_metric', factory)
    pyiqa_cmd.main(['--info', 'lpips'])
    assert json.loads(capsys.readouterr().out) == pyiqa.get_metric_info('lpips')
    with pytest.raises(SystemExit, match='2'):
        pyiqa_cmd.main(['--info', 'not-a-metric'])
    assert 'Unknown metric' in capsys.readouterr().err
    factory.assert_not_called()


def test_invalid_queries():
    """Test that invalid metric queries raise the expected errors."""
    with pytest.raises(KeyError, match='Unknown metric'):
        pyiqa.get_metric_info('missing')
    with pytest.raises(ValueError, match='input_type'):
        pyiqa.list_models(input_type='unknown')
    with pytest.raises(TypeError, match='differentiable'):
        pyiqa.list_models(differentiable='yes')


def test_generated_metric_reference():
    """Test that the generated metric reference is up to date."""
    assert set(SECTIONS) == set(INPUT_TYPES)
    reference = render()
    for name in pyiqa.list_models():
        assert reference.count(f'| `{name}` |') == 1
    assert OUTPUT.read_text(encoding='utf-8') == reference, (
        'Run python -m scripts.generate_metric_reference and commit the result'
    )


@pytest.mark.parametrize(
    'name,minimum',
    [
        ('psnry', 1),
        ('ssimc', 11),
        ('vifp', 41),
        ('uqi', 8),
        ('dss', 8),
        ('srsim', 16),
        ('iw_ssim', 176),
        ('iw_psnr', 176),
        ('psnr_hvs', 8),
        ('psnr_hvsm', 8),
        ('ms_gmsd', 8),
        ('ms_gmsdc', 8),
        ('haarpsi', None),
        ('fsim', None),
        ('gmsd', None),
        ('mdsi', None),
        ('vsi', None),
        ('mad', None),
        ('vif', None),
        ('nlpd', None),
        ('cw_ssim', None),
    ],
)
def test_rgb_batch_scores_and_input_gradients(name, minimum):
    """Check real CPU scores at documented bounds and compare each item alone."""
    info = pyiqa.get_metric_info(name)
    assert info['input_type'] == 'image_pair'
    assert info['supports_batch'] and info['differentiable']
    if minimum is not None:
        assert info['min_size'] == minimum
    side = minimum or 192
    rng = torch.Generator().manual_seed(0)
    x = torch.rand(2, 3, side, side, generator=rng, requires_grad=True)
    # Keep the pair correlated so clamped similarities such as IW-SSIM
    # operate away from their flat region for unrelated images.
    ref = 0.7 * x.detach() + 0.3 * torch.rand(x.shape, generator=rng)
    metric = pyiqa.create_metric(
        name, device='cpu', as_loss=True, loss_reduction='none'
    )
    scores = metric(x, ref).reshape(-1)
    assert scores.shape == (2,)
    assert torch.isfinite(scores).all()
    (grad,) = torch.autograd.grad(scores.sum(), x)
    assert torch.isfinite(grad).all()
    assert (grad.abs().flatten(1).sum(1) > 0).all()
    singles = torch.cat(
        [metric(a[None], b[None]).reshape(-1) for a, b in zip(x.detach(), ref)]
    )
    torch.testing.assert_close(scores, singles, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('name', ['entropy', 'piqe'])
def test_no_reference_batch_scores(name):
    """Check NR image-only dispatch and per-image results without downloads."""
    info = pyiqa.get_metric_info(name)
    assert info['input_type'] == 'image'
    assert info['supports_batch'] is True
    assert info['differentiable'] is False
    metric = pyiqa.create_metric(name, device='cpu')
    images = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    scores = metric(images).reshape(-1)
    singles = torch.stack([metric(image[None]).reshape(()) for image in images])
    torch.testing.assert_close(scores, singles)
