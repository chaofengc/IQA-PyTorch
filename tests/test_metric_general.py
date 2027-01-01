"""General metric tests for calibration, device consistency and gradients."""

import copy
import weakref
from functools import wraps
from pathlib import Path

import pandas as pd
import pytest
import torch

import pyiqa
from pyiqa.utils import imread2tensor

# All metrics use the same tolerances when comparing with reference scores.
CALIBRATION_ATOL = 1e-2
CALIBRATION_RTOL = 6e-2

# CPU/GPU consistency is checked independently of reference accuracy.
ATOL = 1e-2
RTOL = 1e-2

REF_IMG_DIR = './ResultsCalibra/ref_dir'
DIST_IMG_DIR = './ResultsCalibra/dist_dir'
OFFICIAL_RESULT_FILE = './ResultsCalibra/results_official.csv'
CALBR_SUMMARY_FILE = './ResultsCalibra/calibration_summary.csv'

# These metrics need different inputs or execution modes for coverage.
CONSISTENCY_AND_GRADIENT_EXCLUSIONS = (
    'fid',
    'fid_dinov2',
    'sfid',
    'topiq*-face*',
    'compare2score',
    'qalign*',
    'qrealign*',
)


def metrics_with_official_results():
    """Load the official reference scores as a DataFrame indexed by metric."""
    return pd.read_csv(
        OFFICIAL_RESULT_FILE, index_col='Method', keep_default_na=False, na_values=['']
    )


def calibration_summary(scores):
    """Compute statistics from the displayed image scores, skipping missing pairs."""
    references = scores.loc[~scores.index.str.endswith('(ours)')]
    references = references.rename(index=lambda name: name + '(ours)')
    errors = (scores - references).abs()
    return scores.assign(
        Mean=scores.mean(axis=1).round(5),
        MAE=errors.mean(axis=1).round(5),
    )


def test_calibration_summary_partial_reference():
    """Test that calibration summary MAE skips missing reference pairs."""
    scores = pd.DataFrame(
        [[1.0, 3.0, None], [1.1, 2.9, 8.0]], index=['metric', 'metric(ours)']
    )
    summary = calibration_summary(scores)
    assert summary['Mean'].tolist() == [2.0, 4.0]
    assert pd.isna(summary.loc['metric', 'MAE'])
    assert summary.loc['metric(ours)', 'MAE'] == 0.1


@pytest.fixture(scope='module')
def calibration_batches():
    """Group matching pairs by shape and keep their CSV column names."""
    names = metrics_with_official_results().columns
    for folder in (REF_IMG_DIR, DIST_IMG_DIR):
        files = {
            p.name
            for p in Path(folder).iterdir()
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
def test_topiq_attention_without_weights(layer_type, comparison_device, monkeypatch):
    """Test that ToPIQ attention layers match a reference forward and backward pass."""
    from pyiqa.archs.topiq_arch import TransformerDecoderLayer, TransformerEncoderLayer

    device = comparison_device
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
    """Test that ToPIQ releases processed feature maps between levels."""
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
                assert all(ref() is None for ref in features[level + 1 :])
            checked_levels.append(level)

        pool.register_forward_pre_hook(check_features)

    image = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        metric(image, image)
    assert checked_levels == list(reversed(range(len(metric.net.weight_pool))))


def _mps_fallback(test):
    """Retry unsupported MPS operations on CPU, never numerical failures."""

    @wraps(test)
    def run(*, device, **kwargs):
        try:
            return test(device=device, **kwargs)
        except (TypeError, NotImplementedError) as exc:
            message = str(exc)
            if device.type != 'mps' or not (
                "MPS framework doesn't support float64" in message
                or 'not currently implemented for the MPS device' in message
            ):
                raise
        return test(device=torch.device('cpu'), **kwargs)

    return run


@pytest.mark.network
@pytest.mark.calibration
@pytest.mark.parametrize(
    'metric_name',
    metrics_with_official_results().index.drop(['lar_iqa', 'lar_iqa-mlp']),
)
@_mps_fallback
def test_match_official_with_given_cases(calibration_batches, metric_name, device):
    """Test that metric scores match official results within calibration tolerances."""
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
    scores = pd.read_csv(CALBR_SUMMARY_FILE, index_col='Method').drop(
        columns=['Mean', 'MAE'], errors='ignore'
    )
    assert scores.columns.equals(official.index)
    scores.loc[metric_name] = official.round(4)
    scores.loc[metric_name + '(ours)'] = actual.round(4)
    calibration_summary(scores.sort_index()).to_csv(CALBR_SUMMARY_FILE)

    # Some images have no independent reference for this metric yet.
    expected = official.dropna()
    assert not expected.empty and torch.isfinite(torch.tensor(expected.values)).all()
    errors = (actual.loc[expected.index] - expected).abs()
    limit = CALIBRATION_ATOL + CALIBRATION_RTOL * expected.abs()
    failures = errors[errors > limit]
    assert failures.empty, f'{metric_name} absolute errors: {failures.to_dict()}'


def _eval_metric(name, device, **kwargs):
    metric = pyiqa.create_metric(name, device=device, **kwargs)
    metric.eval()
    if hasattr(metric.net, 'test_sample'):
        metric.net.test_sample = 1
    return metric


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.gpu
@pytest.mark.parametrize(
    'metric_name',
    pyiqa.list_models(
        exclude_filters=[
            *CONSISTENCY_AND_GRADIENT_EXCLUSIONS,
            'ahiq',
            'vsi',
            'clipscore',
            'tres',
            'tres-koniq',
            'inception_score',
            'fgresq_pair',  # structured pair output, not a single score tensor
        ]
    ),
)
@_mps_fallback
def test_cpu_gpu_consistency(metric_name, device):
    """Test if the metric results are consistent between CPU and GPU.

    ahiq, fid, vsi are not tested because:
        1. ahiq uses random patch sampling;
        2. fid requires directory inputs;
        3. vsi will output NaN with random input.
    """
    if device.type == 'cpu':
        pytest.skip(f'No supported GPU backend for {metric_name}')
    x_cpu = torch.rand(1, 3, 224, 224)
    y_cpu = torch.rand_like(x_cpu)
    metric_cpu = _eval_metric(metric_name, 'cpu')
    metric_gpu = _eval_metric(metric_name, device)
    score_cpu = metric_cpu(x_cpu, y_cpu)
    score_gpu = metric_gpu(x_cpu.to(device), y_cpu.to(device))

    assert torch.allclose(score_cpu, score_gpu.cpu(), atol=ATOL, rtol=RTOL), (
        f'Metric {metric_name} results mismatch between CPU and GPU.'
    )


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.parametrize(
    'metric_name',
    pyiqa.list_models(
        exclude_filters=[
            *CONSISTENCY_AND_GRADIENT_EXCLUSIONS,
            'scorelens*',  # Inference uses 8-bit image preprocessing.
            'pi',
            'nrqm',
            'bliinds2',  # The predictor selects a discrete score by argmin.
            'sseq',  # Integer histograms and quantized image pyramid.
            'diivine',  # Discrete bins and fitted shape lookup.
            'fgresq_pair',  # pair inference is not exposed as a scalar training loss
            'mad',
            'vsi',
            'clipscore',
            'entropy',
            'inception_score',
        ]
    ),
)
@_mps_fallback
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

    metric = _eval_metric(metric_name, device, as_loss=True)
    score = metric(x, y)
    if isinstance(score, tuple):
        score = score[0]
    score.sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    if torch.cuda.is_available():
        del x
        del y
        torch.cuda.empty_cache()


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.parametrize(
    'metric_name',
    pyiqa.list_models(
        exclude_filters=['sfid', 'fid', 'fid_dinov2', 'inception_score', 'clipscore']
    ),
)
@_mps_fallback
def test_forward(metric_name, device):
    """Test that each metric's forward pass returns a score."""
    if 'qalign' in metric_name and device.type != 'cuda':
        pytest.skip('Q-Align requires CUDA')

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

    metric = _eval_metric(metric_name, device, **kwargs)
    score = metric(x, y)
    assert score is not None

    if torch.cuda.is_available():
        del x
        del y
        del score
        torch.cuda.empty_cache()
