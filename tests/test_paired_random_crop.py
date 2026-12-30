"""Tests for the paired random crop transform."""

import numpy as np
import pytest
import torch
from PIL import Image

from pyiqa.data.transforms import PairedRandomCrop


def _coordinate_image(height, width):
    """Image whose red and green channels hold the row and column of each pixel."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[..., 0] = np.arange(height)[:, None]
    img[..., 1] = np.arange(width)
    # keep every pixel different from the black padding
    img[..., 2] = 255
    return Image.fromarray(img)


@pytest.mark.parametrize('num_imgs', [2, 3])
def test_all_images_get_the_same_crop(num_imgs):
    """Test that all images in a sample get the same random crop."""
    torch.manual_seed(0)
    crop = PairedRandomCrop(32)

    corners = set()
    for _ in range(50):
        imgs = crop([_coordinate_image(60, 80) for _ in range(num_imgs)])
        imgs = [np.array(img) for img in imgs]
        for img in imgs:
            assert img.shape == (32, 32, 3)
            np.testing.assert_array_equal(img, imgs[0])
        corners.add((int(imgs[0][0, 0, 0]), int(imgs[0][0, 0, 1])))

    # the position is random in both directions
    assert len({row for row, _ in corners}) > 5
    assert len({col for _, col in corners}) > 5


def test_pad_if_needed():
    """Test that small images are padded before cropping."""
    torch.manual_seed(0)
    crop = PairedRandomCrop(100, pad_if_needed=True)

    first, second = crop([_coordinate_image(60, 80), _coordinate_image(60, 80)])

    assert first.size == second.size == (100, 100)
    np.testing.assert_array_equal(np.array(first), np.array(second))
    # 40 and 20 pixels are added on each side, so the crop always contains
    # the complete image
    assert (np.array(first)[..., 2] == 255).sum() == 60 * 80
