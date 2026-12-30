"""Render paired 8-bit calibration signals with reproducible acquisition noise."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

# Width, height, sensor noise standard deviation (8-bit levels).
CASES = [(256, 256, 3), (320, 448, 7), (481, 321, 12), (640, 384, 5)]


def render(width, height, seed, noise):
    """Render a deterministic synthetic calibration image with optional noise.

    Args:
        width (int): Image width in pixels.
        height (int): Image height in pixels.
        seed (int): Random seed for reproducible signal and noise.
        noise (float): Standard deviation of additive noise in 8-bit levels.

    Returns:
        PIL.Image.Image: The rendered image.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width] / min(width, height)
    # A broadband texture, a frequency sweep and concentric rings exercise
    # different spatial scales without requiring an external image dataset.
    texture = np.zeros_like(x)
    for sigma in (0.6, 1.5, 4, 12, 32):
        band = gaussian_filter(rng.standard_normal(x.shape), sigma)
        texture += band / band.std() * sigma**0.25
    radius = np.hypot(x - 0.36, y - 0.43)
    waves = np.where(radius < 0.28, np.cos(220 * radius), np.sin(90 * x**2 + 7 * y))
    rgb = np.stack([np.cos(8 * x), np.sin(9 * y), np.cos(7 * (x + y))], axis=-1)
    signal = 126 + 25 * rgb + (13 * texture + 32 * waves)[..., None]
    samples = signal + noise * rng.standard_normal(signal.shape)
    return Image.fromarray(np.clip(np.rint(samples), 0, 255).astype(np.uint8))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1] / 'ResultsCalibra'
    for seed, (width, height, noise) in enumerate(CASES, start=1):
        for folder, sigma in [('ref_dir', 0), ('dist_dir', noise)]:
            render(width, height, seed, sigma).save(
                root / folder / f'S{width}x{height}.png'
            )
