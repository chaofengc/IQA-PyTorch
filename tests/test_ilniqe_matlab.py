"""ILNIQE intermediate checks without pretrained model weights."""

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from pyiqa.archs.niqe_arch import _ilniqe_magnitude
from pyiqa.matlab_utils import imresize_uint8


def test_ilniqe_uint8_resize():
    """Test that uint8 resize matches MATLAB imresize on calibration pixels."""
    # MATLAB R2026b imresize on I19. These pixels exercise both half-up
    # rounding and the order of operations in the coordinate calculation.
    path = Path(__file__).resolve().parents[1] / 'ResultsCalibra/dist_dir/I19.bmp'
    with Image.open(path) as image:
        rgb = pil_to_tensor(image.convert('RGB')).double().unsqueeze(0)
    result = imresize_uint8(rgb, sizes=(524, 524))
    assert result[0, :, 458, 3].tolist() == [210, 219, 162]
    assert result[0, :, 13, 327].tolist() == [146, 155, 98]


def test_ilniqe_flat_patch_gradients():
    """Test that flat-patch magnitudes match the reference and keep gradients."""
    dx = torch.tensor([0.0, 3e-14, 3.0], dtype=torch.double, requires_grad=True)
    dy = dx.new_tensor([0.0, 4e-14, 4.0])
    magnitude = _ilniqe_magnitude(dx, dy)
    expected = dx.new_tensor([0.0, 5e-14, 5.0]) + torch.finfo(dx.dtype).eps
    torch.testing.assert_close(magnitude, expected, atol=0, rtol=1e-14)
    magnitude.sum().backward()
    assert torch.isfinite(dx.grad).all()
