"""Tests for batched crop inference in multi-scale architectures."""

import torch
import torch.nn as nn

from pyiqa.archs import ahiq_arch, maniqa_arch, tres_arch
from pyiqa.archs.arch_util import uniform_crop


def make_model(cls):
    """Create an uninitialized model instance with Module state ready."""
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    return model


def test_ahiq_crop_batches_preserve_scores_and_gradients(monkeypatch):
    """Test that AHIQ crop batching preserves scores and gradients."""
    model = make_model(ahiq_arch.AHIQ).eval()
    model.crops = 7
    model.crop_size = 2
    batch_sizes = []

    def regress_score(x, y):
        batch_sizes.append(len(x))
        return (x[:, 0, 0, 0] + 2 * y[:, 0, -1, -1]).unsqueeze(1)

    monkeypatch.setattr(model, 'regress_score', regress_score)
    x = torch.rand(2, 3, 4, 4, requires_grad=True)
    y = torch.rand(2, 3, 4, 4, requires_grad=True)
    x_crops, y_crops = uniform_crop([x, y], 2, model.crops)
    expected = regress_score(x_crops, y_crops).reshape(2, model.crops, 1).mean(1)
    expected_grads = torch.autograd.grad(expected.sum(), (x, y))
    batch_sizes.clear()

    actual = model(x, y)
    actual_grads = torch.autograd.grad(actual.sum(), (x, y))

    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)
    assert batch_sizes == [5, 5, 4]

    model.train()
    batch_sizes.clear()
    model(torch.rand(6, 3, 4, 4), torch.rand(6, 3, 4, 4))
    assert batch_sizes == [6]


def test_maniqa_crop_batches_preserve_weighted_scores_and_gradients(monkeypatch):
    """Test that MANIQA crop batching preserves weighted scores and gradients."""
    model = make_model(maniqa_arch.MANIQA).eval()
    model.test_sample = 7
    model.default_mean = torch.zeros(1, 3, 1, 1)
    model.default_std = torch.ones(1, 3, 1, 1)
    batch_sizes = []

    def patch_outputs(x):
        batch_sizes.append(len(x))
        values = x[:, 0, 0, 0]
        scores = torch.stack((values, 2 * values + 1), dim=1).unsqueeze(-1)
        weights = torch.stack((values + 1, 2 - values), dim=1).unsqueeze(-1)
        return scores, weights

    monkeypatch.setattr(model, '_forward_patches', patch_outputs)
    monkeypatch.setattr(
        maniqa_arch,
        'uniform_crop',
        lambda x, crop_size, crop_num: uniform_crop(x, 2, crop_num),
    )
    monkeypatch.setattr(
        maniqa_arch,
        'random_crop',
        lambda x, crop_size, crop_num: x[..., :2, :2],
    )
    x = torch.rand(2, 3, 4, 4, requires_grad=True)
    scores, weights = patch_outputs(uniform_crop(x, 2, model.test_sample))
    scores, weights = scores.reshape(2, -1), weights.reshape(2, -1)
    expected = (scores * weights).sum(1) / (weights.sum(1) + 1e-8)
    expected_grad = torch.autograd.grad(expected.sum(), x)[0]
    batch_sizes.clear()

    actual = model(x)
    actual_grad = torch.autograd.grad(actual.sum(), x)[0]

    torch.testing.assert_close(actual[:, 0], expected)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert batch_sizes == [5, 5, 4]

    model.train()
    batch_sizes.clear()
    model(torch.rand(6, 3, 4, 4))
    assert batch_sizes == [6]


class PositionEmbedding(nn.Module):
    """Stub positional embedding returning zeros."""

    def forward(self, x):
        """Return zeros with the same shape as the input."""
        return torch.zeros_like(x)


class Transformer(nn.Module):
    """Stub transformer returning its input unchanged."""

    def forward(self, x, pos):
        """Return the input tensor unchanged."""
        return x


def test_tres_skips_flip_only_in_evaluation(monkeypatch):
    """Test that TReS applies its flip only during training."""
    model = make_model(tres_arch.TReS)
    model.default_mean = torch.zeros(1, 3, 1, 1)
    model.default_std = torch.ones(1, 3, 1, 1)
    model.test_sample = 1
    model.dim_modelt = 4
    model.model = nn.Identity()
    model.position_embedding = PositionEmbedding()
    model.transformer = Transformer()
    model.fc2 = nn.Linear(4, 1)
    model.fc = nn.Linear(2, 1)
    model.consistency = nn.L1Loss()
    model.avg7 = nn.AvgPool2d(7)
    for name in (
        'avg8',
        'avg4',
        'avg2',
        'drop2d',
        'L2pooling_l1',
        'L2pooling_l2',
        'L2pooling_l3',
        'L2pooling_l4',
    ):
        setattr(model, name, nn.Identity())
    calls = []

    def backbone(backbone_model, x):
        calls.append(x)
        feature = x.mean(dim=1, keepdim=True)
        return feature, feature, feature, feature, feature

    monkeypatch.setattr(model, 'forward_backbone', backbone)
    monkeypatch.setattr(tres_arch, 'uniform_crop', lambda x, size, count: x)
    monkeypatch.setattr(tres_arch, 'random_crop', lambda x, size, count: x)
    x = torch.rand(2, 3, 7, 7, requires_grad=True)

    model.eval()
    actual = model(x)
    actual_grad = torch.autograd.grad(actual.sum(), x)[0]
    assert len(calls) == 1

    calls.clear()
    model.train()
    expected, consistency = model(x)
    expected_grad = torch.autograd.grad(expected.sum(), x)[0]
    assert len(calls) == 2
    torch.testing.assert_close(calls[1], torch.flip(calls[0], [3]))
    assert consistency.ndim == 0
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)
