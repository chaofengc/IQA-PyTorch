"""Tests for offline HyperNet checkpoint loading."""

import timm
import torch

import pyiqa
from pyiqa.archs.hypernet_arch import HyperNet


def test_hyperiqa_local_pretrained_model_path_does_not_download_backbone(
    monkeypatch, tmp_path
):
    """Test that a local HyperIQA checkpoint does not download the backbone."""
    real_create_model = timm.create_model

    template = HyperNet(pretrained=False, backbone_pretrain=False)
    ckpt_path = tmp_path / 'HyperIQA-local.pth'
    torch.save({'params': template.state_dict()}, ckpt_path)

    # Guard against any remote pretrained=True download when loading from local path.
    def _offline_create_model(model_name, pretrained=True, **kwargs):
        if pretrained:
            raise AssertionError(
                f'Unexpected remote download attempt for {model_name} (pretrained=True)'
            )
        return real_create_model(model_name, pretrained=False, **kwargs)

    monkeypatch.setattr(timm, 'create_model', _offline_create_model)
    metric = pyiqa.create_metric(
        'hyperiqa', device='cpu', pretrained_model_path=str(ckpt_path)
    )
    assert isinstance(metric.net, HyperNet)

    # Also verify pretrained=False with explicit pretrained_model_path stays offline.
    metric_unpretrained_flag = HyperNet(
        pretrained=False, pretrained_model_path=str(ckpt_path)
    )
    assert isinstance(metric_unpretrained_flag, HyperNet)


def test_backbone_pretraining_defaults(monkeypatch):
    """Test that backbone pretraining defaults on and follows the flag."""
    real_create_model = timm.create_model
    seen_flags = []

    def _record_create_model(model_name, pretrained=True, **kwargs):
        seen_flags.append(pretrained)
        return real_create_model(model_name, pretrained=False, **kwargs)

    monkeypatch.setattr(timm, 'create_model', _record_create_model)
    HyperNet(pretrained=False)
    HyperNet(pretrained=False, backbone_pretrain=False)
    assert seen_flags == [True, False]
