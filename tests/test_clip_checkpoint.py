"""Exercise CLIP checkpoint loading without downloading pretrained weights."""

import pytest
import torch

import pyiqa
from pyiqa.archs import afineclip_model, clip_model


class _TinyCLIP(clip_model.CLIP):
    """Keep CLIP parameter names but avoid tracing the full attention graph."""

    def forward(self, image):
        return image


@pytest.fixture
def tiny_clip():
    return _TinyCLIP(
        embed_dim=16,
        image_resolution=16,
        vision_layers=1,
        vision_width=64,
        vision_patch_size=8,
        context_length=4,
        vocab_size=8,
        transformer_width=64,
        transformer_heads=1,
        transformer_layers=1,
    ).eval()


def test_laion_aes_without_public_jit_loader(tiny_clip, tmp_path, monkeypatch):
    # PyTorch 2.16 also removed the public trace entry point.
    from torch.jit._trace import trace

    path = tmp_path / 'ViT-L-14.pt'
    trace(tiny_clip, torch.ones(1, 3, 16, 16)).save(str(path))
    monkeypatch.delattr(torch.jit, 'load', raising=False)
    monkeypatch.delattr(torch.jit, 'trace', raising=False)
    monkeypatch.setattr(clip_model, '_download', lambda url, root: str(path))
    metric = pyiqa.create_metric('laion_aes', device='cpu', pretrained=False)
    scores = metric(torch.rand(2, 3, 16, 16))
    assert scores.shape == (2, 1)
    assert torch.isfinite(scores).all()

    with pytest.warns(UserWarning, match='Using eager CLIP'):
        model = clip_model.load(str(path), device='cpu', jit=True)
    assert isinstance(model, clip_model.CLIP)


@pytest.mark.parametrize('loader', [clip_model, afineclip_model])
def test_clip_local_state_dict(tiny_clip, tmp_path, loader):
    path = tmp_path / 'weights.pt'
    torch.save(tiny_clip.state_dict(), path)
    loaded = loader.load(str(path), device='cpu')
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    torch.testing.assert_close(
        model.token_embedding.weight, tiny_clip.token_embedding.weight
    )
