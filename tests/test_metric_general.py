import copy
import weakref
from pathlib import Path

import pytest
import pyiqa
import torch
from pyiqa.utils import imread2tensor
import pandas as pd

# absolute and relative tolerance of the difference between our implementation and official results
ATOL = 1e-2
RTOL = 1e-2

# Calibration overrides (atol, rtol). Use absolute limits where the error
# stays small across the score range. Compare unrounded scores, especially NLPD.
TOL_DICT = {
    'cw_ssim': (5e-4, 0.0),
    'dists': (5e-4, 0.0),
    'entropy': (5e-4, 0.0),
    'fsim': (5e-4, 0.0),
    'gmsd': (5e-4, 0.0),
    'lpips': (5e-4, 0.0),
    'mad': (5e-2, 0.0),
    'ms_ssim': (6e-3, 0.0),
    'niqe': (6e-2, 0.0),
    'nlpd': (1e-6, 1e-6),
    'nrqm': (5e-3, 0.0),
    'pi': (5e-3, 0.0),
    'piqe': (6e-3, 0.0),
    'psnr': (6e-3, 0.0),
    'ssim': (1e-3, 0.0),
    'vif': (1e-3, 0.0),
    # I08 differs by about 0.282 at a BRISQUE reference score of 5.358.
    'brisque': (1e-2, 6e-2),
    'ckdn': (1e-2, 2e-2),
    'ilniqe': (1e-2, 4e-2),
    'niqe_matlab': (1e-2, 4e-2),
    'musiq': (1e-2, 3e-2),
    'musiq-ava': (1e-2, 3e-2),
    'musiq-koniq': (1e-2, 3e-2),
    'musiq-paq2piq': (1e-2, 3e-2),
    'musiq-spaq': (1e-2, 3e-2),
    'laion_aes': (1e-2, 2e-2),
}

REF_IMG_DIR = './ResultsCalibra/ref_dir'
DIST_IMG_DIR = './ResultsCalibra/dist_dir'
OFFICIAL_RESULT_FILE = './ResultsCalibra/results_official.csv'
CALBR_SUMMARY_FILE = './ResultsCalibra/calibration_summary.csv'


def metrics_with_official_results():
    return pd.read_csv(
        OFFICIAL_RESULT_FILE, index_col='Method', keep_default_na=False, na_values=['']
    )


@pytest.fixture(scope='module')
def calibration_batches():
    """Group matching pairs by shape and keep their CSV column names."""
    names = metrics_with_official_results().columns
    for folder in (REF_IMG_DIR, DIST_IMG_DIR):
        files = {
            p.name for p in Path(folder).iterdir()
            if p.suffix.lower() in {'.bmp', '.png', '.jpg', '.jpeg'}
        }
        assert files == set(names), f'Calibration files differ from CSV in {folder}'

    groups = {}
    for name in names:
        ref = imread2tensor(str(Path(REF_IMG_DIR) / name))
        dist = imread2tensor(str(Path(DIST_IMG_DIR) / name))
        assert ref.shape == dist.shape, f'Mismatched calibration pair {name}'
        groups.setdefault(ref.shape, []).append((name, dist, ref))

    batches = []
    for pairs in groups.values():
        filenames, distorted, references = zip(*pairs)
        batches.append((filenames, torch.stack(distorted), torch.stack(references)))
    return batches


@pytest.mark.parametrize('layer_type', ['encoder', 'decoder'])
@pytest.mark.parametrize(
    'device',
    ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='GPU not available'
    ))],
)
def test_topiq_attention_without_weights(layer_type, device, monkeypatch):
    from pyiqa.archs.topiq_arch import TransformerDecoderLayer, TransformerEncoderLayer

    layer_class = (
        TransformerEncoderLayer if layer_type == 'encoder' else TransformerDecoderLayer
    )
    layer = layer_class(8, 2, dim_feedforward=16, dropout=0).to(device).eval()
    reference = copy.deepcopy(layer)
    attention_name = 'self_attn' if layer_type == 'encoder' else 'multihead_attn'
    attention = getattr(layer, attention_name)
    reference_attention = getattr(reference, attention_name)
    attention_forward = attention.forward
    reference_forward = reference_attention.forward
    requested_weights = []

    def capture_weights(*args, **kwargs):
        requested_weights.append(kwargs.get('need_weights', True))
        return attention_forward(*args, **kwargs)

    def use_weights(*args, **kwargs):
        kwargs['need_weights'] = True
        return reference_forward(*args, **kwargs)

    monkeypatch.setattr(attention, 'forward', capture_weights)
    monkeypatch.setattr(reference_attention, 'forward', use_weights)
    inputs = [torch.randn(5, 2, 8, device=device, requires_grad=True)]
    if layer_type == 'decoder':
        inputs.append(torch.randn(7, 2, 8, device=device, requires_grad=True))
    reference_inputs = [x.detach().clone().requires_grad_() for x in inputs]

    output = layer(*inputs)
    reference_output = reference(*reference_inputs)
    torch.testing.assert_close(output, reference_output, rtol=1e-4, atol=1e-5)
    output.square().sum().backward()
    reference_output.square().sum().backward()
    for x, reference_x in zip(inputs, reference_inputs):
        torch.testing.assert_close(x.grad, reference_x.grad, rtol=1e-4, atol=1e-5)
    for param, reference_param in zip(layer.parameters(), reference.parameters()):
        if param.grad is None or reference_param.grad is None:
            assert param.grad is None and reference_param.grad is None
        else:
            torch.testing.assert_close(
                param.grad, reference_param.grad, rtol=1e-4, atol=1e-5
            )
    assert requested_weights == [False]
    assert not hasattr(layer, 'attn_map')


@pytest.mark.parametrize('metric_name', ['topiq_nr', 'topiq_fr'])
def test_topiq_releases_processed_features(metric_name):
    metric = pyiqa.create_metric(
        metric_name, device='cpu', pretrained=False, backbone_pretrain=False
    )
    feature_refs = []
    checked_levels = []

    def capture_features(module, inputs, output):
        feature_refs.append([weakref.ref(feature) for feature in output])

    metric.net.semantic_model.register_forward_hook(capture_features)
    for level, pool in enumerate(metric.net.weight_pool):
        def check_features(module, inputs, level=level):
            assert feature_refs
            for features in feature_refs:
                assert all(ref() is None for ref in features[level + 1:])
            checked_levels.append(level)

        pool.register_forward_pre_hook(check_features)

    image = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        metric(image, image)
    assert checked_levels == list(reversed(range(len(metric.net.weight_pool))))


@pytest.mark.calibration
@pytest.mark.parametrize('metric_name', metrics_with_official_results().index)
def test_match_official_with_given_cases(calibration_batches, metric_name, device):
    official = metrics_with_official_results().loc[metric_name]
    metric = pyiqa.create_metric(metric_name, device=device)
    measured = {}
    for names, dist, ref in calibration_batches:
        scores = metric(dist, ref).detach().cpu().reshape(-1)
        assert len(scores) == len(names) and torch.isfinite(scores).all(), (
            f'Invalid {metric_name} scores for {names}: {scores}'
        )
        measured.update(zip(names, scores.tolist()))

    actual = pd.Series(measured).loc[official.index]
    summary = pd.read_csv(CALBR_SUMMARY_FILE, index_col='Method')
    assert summary.columns.equals(official.index)
    summary.loc[metric_name] = official.round(4)
    summary.loc[metric_name + '(ours)'] = actual.round(4)
    summary.sort_index().to_csv(CALBR_SUMMARY_FILE)

    # Some images have no independent reference for this metric yet.
    expected = official.dropna()
    assert not expected.empty and torch.isfinite(torch.tensor(expected.values)).all()
    atol, rtol = TOL_DICT.get(metric_name, (ATOL, RTOL))
    errors = (actual.loc[expected.index] - expected).abs()
    failures = errors[errors > atol + rtol * expected.abs()]
    assert failures.empty, f'{metric_name} absolute errors: {failures.to_dict()}'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU not available')
@pytest.mark.parametrize(
    ('metric_name'),
    [
        (k)
        for k in pyiqa.list_models()
        if k
        not in [
            'ahiq',
            'fid',
            'vsi',
            'clipscore',
            'topiq_nr-face',
            'tres',
            'tres-koniq',
            'inception_score',
            'qalign',
            'fgresq_pair',  # structured pair output, not a single score tensor
        ]
    ],
)
def test_cpu_gpu_consistency(metric_name):
    """Test if the metric results are consistent between CPU and GPU.
    ahiq, fid, vsi are not tested because:
        1. ahiq uses random patch sampling;
        2. fid requires directory inputs;
        3. vsi will output NaN with random input.
    """
    x_cpu = torch.rand(1, 3, 224, 224)
    x_gpu = x_cpu.cuda()
    y_cpu = torch.rand(1, 3, 224, 224)
    y_gpu = y_cpu.cuda()

    metric_cpu = pyiqa.create_metric(metric_name, device='cpu')
    metric_gpu = pyiqa.create_metric(metric_name, device='cuda')
    metric_cpu.eval()
    metric_gpu.eval()

    if hasattr(metric_cpu.net, 'test_sample'):
        metric_cpu.net.test_sample = 1
    if hasattr(metric_gpu.net, 'test_sample'):
        metric_gpu.net.test_sample = 1

    score_cpu = metric_cpu(x_cpu, y_cpu)
    score_gpu = metric_gpu(x_gpu, y_gpu)

    assert torch.allclose(score_cpu, score_gpu.cpu(), atol=ATOL, rtol=RTOL), (
        f'Metric {metric_name} results mismatch between CPU and GPU.'
    )


@pytest.mark.parametrize(
    ('metric_name'),
    [
        (k)
        for k in pyiqa.list_models()
        if k
        not in [
            'pi',
            'nrqm',
            'fid',
            'fgresq_pair',  # pair inference is not exposed as a scalar training loss
            'mad',
            'vsi',
            'clipscore',
            'entropy',
            'topiq_nr-face',
            'inception_score',
        ]
    ],
)
def test_gradient_backward(metric_name, device):
    """Test if the metric can be used in a gradient descent process.
    pi, nrqm and fid are not tested because they are not differentiable.
    mad and vsi give NaN with random input.
    """
    size = (2, 3, 224, 224)
    if 'swin' in metric_name:
        size = (2, 3, 384, 384)

    x = torch.randn(*size).to(device)
    y = torch.randn(*size).to(device)
    x.requires_grad_()

    metric = pyiqa.create_metric(metric_name, as_loss=True, device=device)
    metric.eval()
    if hasattr(metric.net, 'test_sample'):
        metric.net.test_sample = 1

    score = metric(x, y)
    if isinstance(score, tuple):
        score = score[0]
    score.sum().backward()

    assert torch.isnan(x.grad).sum() == 0, (
        f'Metric {metric_name} cannot be used in a gradient descent process.'
    )

    if torch.cuda.is_available():
        del x
        del y
        torch.cuda.empty_cache()


@pytest.mark.parametrize(
    ('metric_name'),
    [
        (k)
        for k in pyiqa.list_models()
        if k not in ['sfid', 'fid', 'fid_dinov2', 'inception_score', 'clipscore']
    ],
)
def test_forward(metric_name, device):
    """Test if the metric can be used in a gradient descent process.
    pi, nrqm and fid are not tested because they are not differentiable.
    mad and vsi give NaN with random input.
    """
    kwargs = {}
    size = (2, 3, 224, 224)
    if 'swin' in metric_name:
        size = (2, 3, 384, 384)
    if 'qalign' in metric_name or 'compare2score' in metric_name:
        size = (1, 3, 224, 224)
    if 'afine' in metric_name:
        size = (1, 3, 256, 256)

    if 'face' in metric_name:
        size = (1, 3, 224, 224)
        kwargs['align_crop_face'] = False

    x = torch.rand(*size).to(device)
    y = torch.rand(*size).to(device)

    if 'qalign' in metric_name and not torch.cuda.is_available():
        return

    metric = pyiqa.create_metric(metric_name, device=device, **kwargs)
    metric.eval()
    if hasattr(metric.net, 'test_sample'):
        metric.net.test_sample = 1

    score = metric(x, y)

    if torch.cuda.is_available():
        del x
        del y
        del score
        torch.cuda.empty_cache()
