"""Exercise LIQE text encoding without downloading CLIP weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from pyiqa.archs.liqe_arch import LIQE


@pytest.mark.parametrize('cached', [False, True], ids=['constructor-prompts', 'cached'])
def test_explicit_tokens_and_normalization(cached):
    """Test that explicit tokens are encoded and normalized."""
    encoder = Mock()
    encoder.parameters.return_value = iter([torch.empty(0)])
    encoder.encode_text.return_value = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    model = SimpleNamespace(clip_model=encoder)
    if not cached:
        model.joint_texts = torch.tensor([1])
    tokens = torch.tensor([2])

    features = LIQE.get_text_features(model, tokens)

    encoder.encode_text.assert_called_once_with(tokens)
    torch.testing.assert_close(features, torch.tensor([[0.6, 0.8], [0.0, 1.0]]))


@pytest.mark.parametrize('source,target', [('cpu', 'cuda:0'), ('cuda:0', 'cpu')])
def test_tokens_follow_encoder_device(source, target):
    """Test that tokens are moved to the encoder device before encoding."""
    encoder = Mock()
    encoder.parameters.return_value = iter([SimpleNamespace(device=target)])
    encoder.encode_text.return_value = torch.ones(1, 2)
    tokens = Mock(device=source)
    model = SimpleNamespace(clip_model=encoder)

    LIQE.get_text_features(model, tokens)

    tokens.to.assert_called_once_with(target)
    encoder.encode_text.assert_called_once_with(tokens.to.return_value)
