"""Tests for NOVA default URLs and checkpoint selection."""

import pytest
import torch.nn as nn

from pyiqa.archs import nova_arch


def test_default_urls_follow_hf_endpoint(check_model_urls):
    """Test that NOVA default URLs follow the configured HF endpoint."""
    check_model_urls(
        nova_arch.__name__,
        'abhijay/NOVA',
        {'nvs': 'NOVA_NVS-d141bf14.pth', 'baseline': 'NOVA_baseline-6496f507.pth'},
    )


@pytest.mark.parametrize('variant', ['nvs', 'baseline'])
def test_nova_uses_default_url_and_preserves_override(variant, monkeypatch):
    """Test that NOVA loads the default URL and keeps a custom override."""
    monkeypatch.setattr(
        nova_arch.timm, 'create_model', lambda *args, **kwargs: nn.Identity()
    )
    paths = []
    monkeypatch.setattr(
        nova_arch.NOVA, '_load_checkpoint', lambda self, path: paths.append(path)
    )

    nova_arch.NOVA(variant=variant)
    nova_arch.NOVA(variant=variant, pretrained_model_path='/local/checkpoint.pth')
    nova_arch.NOVA(variant=variant, pretrained=False)

    assert paths == [nova_arch.default_model_urls[variant], '/local/checkpoint.pth']
