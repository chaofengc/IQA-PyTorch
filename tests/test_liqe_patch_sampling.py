"""Tests for LIQE spatial patch sampling during training."""

from unittest.mock import Mock

import pytest
import torch

from pyiqa.archs.liqe_arch import LIQE


@pytest.mark.parametrize('batch_size,patches_per_image', [(1, 2), (2, 1)])
def test_training_samples_spatial_patches(batch_size, patches_per_image):
    """Test that training samples the expected spatial patch per image."""
    # Keep the real forward path through patch selection, but skip CLIP weights.
    model = LIQE.__new__(LIQE)
    torch.nn.Module.__init__(model)
    model.step = 224
    model.num_patch = 1
    model.default_mean = torch.tensor(0.0)
    model.default_std = torch.tensor(1.0)
    model.mtl = False
    model.text_features = torch.eye(5)
    model.clip_model = Mock()
    model.clip_model.logit_scale = torch.tensor(0.0)
    model.clip_model.encode_image.return_value = torch.ones(batch_size, 5)

    images = torch.zeros(batch_size, 3, 224, patches_per_image * 224)
    if patches_per_image == 2:
        images[..., 224:] = 1
    else:
        images[1] = 1

    # With two available patches this seed selects the right-hand patch.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model(images)
    sampled = model.clip_model.encode_image.call_args.args[0]
    torch.testing.assert_close(sampled, images[..., -224:])
