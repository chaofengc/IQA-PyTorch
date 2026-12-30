"""Batched local statistics used by MATLAB image quality models."""

import torch
import torch.nn.functional as F


def average_subsample(x, factor=None):
    """conv2 with a square averaging kernel, then sample from pixel (1,1)."""
    if factor is None:
        factor = max(1, (min(x.shape[-2:]) + 128) // 256)
    if factor == 1:
        return x
    pad = ((factor - 1) // 2, factor // 2)
    return F.avg_pool2d(F.pad(x, pad * 2), factor)


def gradient_magnitude(x, *, prewitt=False, eps=0.0):
    """Per-channel Scharr or Prewitt magnitude, with optional squared-norm offset."""
    weights = [1 / 3] * 3 if prewitt else [3 / 16, 10 / 16, 3 / 16]
    dx = x.new_tensor(weights)[:, None] * x.new_tensor([-1, 0, 1])
    kernels = torch.stack((dx, dx.T))[:, None]
    gradients = F.conv2d(x.flatten(0, 1)[:, None], kernels, padding=1)
    if eps:
        return (gradients.square().sum(1) + eps).sqrt().reshape_as(x)
    return torch.linalg.vector_norm(gradients, dim=1).reshape_as(x)


def local_moments(x, y, window):
    """Valid-window means, population variances and covariance for gray pairs."""
    samples = torch.cat([x, y, x.square(), y.square(), x * y])
    mx, my, xx, yy, xy = F.conv2d(samples, window).chunk(5)
    return (
        mx,
        my,
        (xx - mx.square()).clamp_min(0),
        (yy - my.square()).clamp_min(0),
        xy - mx * my,
    )


def similarity(x, y, constant, *, eps=0.0):
    """Stabilized similarity map. FSIM and VSI add float32 epsilon."""
    denominator = x.square() + y.square() + constant
    if eps:
        denominator = denominator + eps
    return (2 * x * y + constant) / denominator


def weighted_mean(x, weight):
    """Pool per image, using a uniform mean if all weights vanish."""
    dims = (1, 2, 3)
    total = weight.sum(dims)
    value = (x * weight).sum(dims) / total.clamp_min(torch.finfo(x.dtype).tiny)
    return torch.where(total > 0, value, x.mean(dims))


def gsm_energy(samples):
    """Gaussian scale mixture energy and spectrum of uncentered patch vectors (B,N,D)."""
    n = samples.size(1)
    # Long dot products in float32 can hide the smallest oriented components.
    data = samples.double() if samples.device.type == 'cpu' else samples
    cov = data.transpose(1, 2) @ data / n
    # Metal lacks eigh. Only the small D x D matrix crosses devices.
    values, basis = torch.linalg.eigh(cov.cpu().double() if cov.is_mps else cov)
    values, basis = values.to(samples), basis.to(samples)
    cutoff = values[:, -1:] * torch.finfo(values.dtype).eps
    keep = values > cutoff
    inv = keep / torch.where(keep, values, 1)
    energy = ((samples @ basis).square() * inv[:, None]).mean(-1)
    return energy, values.clamp_min(0)
