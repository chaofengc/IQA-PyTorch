"""Tests for DMM's singular-direction weighting and input gradients."""

import math

import torch

from pyiqa.archs.dmm_arch import _direction_magnitudes, _patch_distance


def test_distinct_singular_values_match_original_formula():
    rng = torch.Generator().manual_seed(28)
    distorted = torch.randn(2, 4, 4, generator=rng, dtype=torch.float64)
    distorted.requires_grad_()
    reference = torch.randn(2, 4, 4, generator=rng, dtype=torch.float64)
    u_dist, s_dist, _ = torch.linalg.svd(distorted)
    u_ref, s_ref, _ = torch.linalg.svd(reference)
    overlap = (u_dist * u_ref).abs().sum(dim=-1)
    weight = overlap.std(dim=-1) / (overlap.mean(dim=-1) + 1e-9)
    expected = (s_ref - s_dist).square().sum(dim=-1) * weight

    actual = _patch_distance(distorted, reference)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), distorted)[0],
        torch.autograd.grad(expected.sum(), distorted)[0],
    )


def test_direction_weights_are_invariant_to_rotations_in_repeated_subspaces():
    values = torch.tensor([3.0, 3.0, 0.0, 0.0], dtype=torch.float64)
    identity = torch.eye(4, dtype=values.dtype)
    rotation = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=values.dtype)
    rotated = torch.block_diag(rotation, rotation) / math.sqrt(2)
    torch.testing.assert_close(
        _direction_magnitudes(identity, values), _direction_magnitudes(rotated, values)
    )


def test_rank_deficient_patches_have_finite_gradients():
    rng = torch.Generator().manual_seed(28)
    values = torch.tensor([[3.0, 3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    distorted = torch.diag_embed(values).requires_grad_()
    reference = torch.randn(2, 4, 4, generator=rng)
    scores = _patch_distance(distorted, reference)
    (grad,) = torch.autograd.grad(scores.sum(), distorted)
    assert torch.isfinite(scores).all()
    assert torch.isfinite(grad).all()
    assert grad[0].abs().sum() > 0
