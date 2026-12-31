"""Tests for metric loss weighting and reduction behavior."""

import pytest
import torch

import pyiqa


@pytest.mark.parametrize('reduction', ['none', 'mean', 'sum'])
def test_scalar_loss_weight_scales_scores_and_gradients(reduction):
    """Test that a scalar loss weight scales scores and gradients."""
    target = torch.tensor([0.25, 0.5]).view(2, 1, 1, 1).requires_grad_()
    ref = torch.zeros_like(target)
    options = {'as_loss': True, 'loss_reduction': reduction, 'device': 'cpu'}
    unweighted = pyiqa.create_metric('psnr', **options)
    weighted = pyiqa.create_metric('psnr', loss_weight=0.5, **options)

    expected = 0.5 * unweighted(target, ref)
    actual = weighted(target, ref)

    torch.testing.assert_close(actual, expected)
    (expected_grad,) = torch.autograd.grad(expected.sum(), target)
    (actual_grad,) = torch.autograd.grad(actual.sum(), target)
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize('reduction', ['none', 'mean', 'sum'])
def test_per_sample_psnr_weights(reduction):
    """Test that per-sample weights are applied under each reduction."""
    target = torch.tensor([0.25, 0.5]).view(2, 1, 1, 1).requires_grad_()
    ref = torch.zeros_like(target)
    weights = torch.tensor([1.0, 3.0])
    metric = pyiqa.create_metric(
        'psnr',
        device='cpu',
        as_loss=True,
        loss_weight=weights,
        loss_reduction=reduction,
    )
    expected = metric.net(target, ref) * weights
    if reduction == 'mean':
        expected = expected.sum() / weights.sum()
    elif reduction == 'sum':
        expected = expected.sum()
    actual = metric(target, ref)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), target),
        torch.autograd.grad(expected.sum(), target),
    )


def test_weighted_column_and_channel_means():
    """Test that weighted reduction computes column and channel means."""
    from pyiqa.losses.loss_util import weight_reduce_loss

    scores = torch.tensor([[2.0], [6.0]])
    weights = torch.tensor([1.0, 3.0])
    assert weight_reduce_loss(scores, weights) == 5
    assert weight_reduce_loss(scores.expand(2, 3), weights[:, None]) == 5
    with pytest.raises(ValueError, match='Weight shape'):
        weight_reduce_loss(scores, torch.ones(3))


def test_fully_masked_batch_has_zero_loss_and_gradients():
    """An empty mask must be safe for both the forward and backward pass."""
    target = torch.tensor([0.25, 0.5]).view(2, 1, 1, 1).requires_grad_()
    metric = pyiqa.create_metric(
        'psnr', device='cpu', as_loss=True, loss_weight=torch.zeros(2)
    )
    loss = metric(target, torch.zeros_like(target))
    loss.backward()
    assert loss.item() == 0
    torch.testing.assert_close(target.grad, torch.zeros_like(target))


def test_small_nonzero_weight_sum_is_not_clamped():
    from pyiqa.losses.loss_util import weight_reduce_loss

    scores = torch.tensor([2.0, 6.0], requires_grad=True)
    loss = weight_reduce_loss(scores, torch.tensor([0.0, 1e-12]))
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(6.0))
    torch.testing.assert_close(scores.grad, torch.tensor([0.0, 1.0]))
