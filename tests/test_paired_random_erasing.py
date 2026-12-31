"""Tests for the paired random erasing transform."""

import numpy as np
import pytest
import torch
from PIL import Image

from pyiqa.data.transforms import PairedRandomErasing, PairedToTensor


def _white_image():
    """Return a white image; every erased pixel becomes zero."""
    return Image.fromarray(np.full((40, 60, 3), 255, dtype=np.uint8))


def test_single_tensor_is_erased():
    """Test that a single image is erased like in torchvision."""
    img = PairedToTensor()(_white_image())

    out = PairedRandomErasing(p=1.0)(img)

    assert out.shape == img.shape
    assert 0 < (out == 0).sum() < out.numel()


def test_single_tensor_is_returned_when_not_erased():
    """Test that a skipped erasing returns the image unchanged."""
    img = PairedToTensor()(_white_image())

    out = PairedRandomErasing(p=0.0)(img)

    assert torch.equal(out, img)


@pytest.mark.parametrize('num_imgs', [2, 3])
def test_all_images_are_erased_at_the_same_place(num_imgs):
    """Test that all images in a sample lose the same region."""
    imgs = PairedToTensor()([_white_image() for _ in range(num_imgs)])

    outs = PairedRandomErasing(p=1.0)(imgs)

    assert 0 < (outs[0] == 0).sum() < outs[0].numel()
    for out in outs[1:]:
        assert torch.equal(out, outs[0])
