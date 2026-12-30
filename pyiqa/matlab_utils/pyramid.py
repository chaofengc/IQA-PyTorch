"""Laplacian and real steerable pyramids following matlabPyrTools."""

import math

import torch
import torch.nn.functional as F

from .functions import fspecial


def gaussian_pyramid(x, levels=3):
    """NRQM and BLIINDS-II sample the Gaussian-filtered image at 2:2:end."""
    kernel = fspecial(3, 0.5, x.size(1)).to(x)
    images = [x]
    for _ in range(levels - 1):
        x = F.conv2d(x, kernel, padding=1, groups=x.size(1))[:, :, 1::2, 1::2]
        images.append(x)
    return images


def _radial_masks(radius):
    # rcosFn tabulates the transition over one octave at 256 intervals.
    pos = (radius + 1).clamp(0, 1) * 256
    lo = pos.floor()
    theta = lo * (math.pi / 512)
    end = theta + math.pi / 512
    high = torch.lerp(theta.sin(), end.sin(), pos - lo)
    low = torch.lerp(theta.cos(), end.cos(), pos - lo)
    return torch.where(pos >= 256, 0, low), high


def steerable_bands(image, levels=2, orientations=6):
    """Return the highpass residual and oriented real responses at each scale."""
    h, w = image.shape[-2:]
    fy, fx = [
        (torch.arange(n, device=image.device, dtype=image.dtype) - n // 2) * (2 / n)
        for n in (h, w)
    ]
    angle = torch.atan2(fy[:, None], fx)
    radius = (fy[:, None].square() + fx.square()).sqrt()
    radius[h // 2, w // 2] = 2 / w
    radius = radius.log2()
    order = orientations - 1
    norm = (
        2**order
        * math.factorial(order)
        / math.sqrt(orientations * math.factorial(2 * order))
    )
    angles = (
        torch.arange(orientations, device=image.device, dtype=image.dtype)
        * math.pi
        / orientations
    )

    def spatial(z):
        return torch.fft.ifft2(torch.fft.ifftshift(z, dim=(-2, -1))).real

    spectrum = torch.fft.fftshift(torch.fft.fft2(image), dim=(-2, -1))
    low, high = _radial_masks(radius)
    hp = spatial(spectrum * high)
    bands = []
    for level in range(levels):
        spectrum = spectrum * low
        low, high = _radial_masks(radius + level + 1)
        # Linear interpolation on the orientation lookup table in buildSFpyrLevs.
        pos = (angle - angles[:, None, None]) * (1024 / math.pi)
        base = pos.floor()
        start = base * (math.pi / 1024)
        angular = norm * torch.lerp(
            start.cos().pow(order),
            (start + math.pi / 1024).cos().pow(order),
            pos - base,
        )
        bands.append(spatial(((-1j) ** order) * (spectrum * high) * angular))
        if level + 1 < levels:
            nh, nw = (h + 1) // 2, (w + 1) // 2
            i, j = h // 2 - nh // 2, w // 2 - nw // 2
            h, w = nh, nw
            spectrum, low, radius, angle = [
                t[..., i : i + h, j : j + w] for t in (spectrum, low, radius, angle)
            ]
    return hp, bands


def laplacian_pyramid(x, levels):
    """Single-channel buildLpyr with binom5 and reflect1 boundaries."""
    taps = x.new_tensor([1, 4, 6, 4, 1])
    kernel = (taps[:, None] * taps[None, :] / 128)[None, None]
    bands = []
    for _ in range(levels - 1):
        low = F.conv2d(F.pad(x, (2,) * 4, 'reflect'), kernel, stride=2)
        expanded = torch.zeros_like(x)
        expanded[:, :, ::2, ::2] = low
        bands.append(x - F.conv2d(F.pad(expanded, (2,) * 4, 'reflect'), kernel))
        x = low
    return bands + [x]
