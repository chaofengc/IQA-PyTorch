import pytest
import torch

import pyiqa


@pytest.mark.parametrize('reduction', ['none', 'mean', 'sum'])
def test_scalar_loss_weight_scales_scores_and_gradients(reduction):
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
