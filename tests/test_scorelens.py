"""Offline ScoreLens checks for both encoders and their shared domain weights."""

import pytest
import torch

import pyiqa
from pyiqa.archs import scorelens_arch


@pytest.fixture
def tiny_vision(monkeypatch):
    monkeypatch.setattr(
        scorelens_arch,
        '_VISION',
        dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=32,
            num_position_embeddings=16,
            deepstack_visual_indexes=[],
        ),
    )


@pytest.mark.usefixtures('tiny_vision')
@pytest.mark.parametrize(
    'metric,variant', [('scorelens', 'base'), ('scorelens_edge_t', 'edge_t')]
)
def test_scorelens_domains_and_batches(metric, variant, tmp_path, monkeypatch):
    # Bootstrap a small local state dict and exercise the actual PyIQA loader.
    path = tmp_path / 'test.pth'
    with monkeypatch.context() as patch, torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        patch.setattr(
            scorelens_arch, 'load_pretrained_network', lambda *args, **kwargs: None
        )
        model = scorelens_arch.ScoreLens(variant=variant)
        if variant == 'edge_t':
            # timm scales its untrained output projection by 0.001.
            torch.nn.init.xavier_uniform_(model.backbone.head.weight)
        torch.save(model.state_dict(), path)

    opts = dict(device='cpu', pretrained_model_path=path)
    quality = pyiqa.create_metric(metric, **opts)
    aesthetics = pyiqa.create_metric(metric + '_iaa', **opts)
    assert quality.net.variant == aesthetics.net.variant == variant
    gray = torch.linspace(0, 1, 2 * 64**2).reshape(2, 1, 64, 64)
    rgb = gray.expand(-1, 3, -1, -1)

    scores = quality(gray)
    assert scores.shape == (2, 1)
    assert ((scores >= 1) & (scores <= 10)).all()
    torch.testing.assert_close(scores, quality(rgb, domain='koniq'))
    torch.testing.assert_close(scores, aesthetics(rgb, domain='koniq'))
    ava = quality(rgb, domain='ava')
    torch.testing.assert_close(ava, aesthetics(rgb))
    assert not torch.allclose(ava, scores)
    torch.testing.assert_close(quality(rgb), scores)

    # Each domain must receive the same preprocessed image.
    inputs = []

    def capture_pixels(_module, args):
        inputs.append(args[0].clone())

    hook = quality.net.backbone.register_forward_pre_hook(capture_pixels)
    try:
        for domain in scorelens_arch._DOMAINS:
            quality(rgb[:1], domain=domain)
    finally:
        hook.remove()
    assert len(inputs) == 6
    assert all(torch.equal(inputs[0], pixels) for pixels in inputs[1:])

    with pytest.raises(ValueError, match='domain'):
        quality(rgb, domain='unknown')


def test_edge_resize():
    rgb = torch.zeros(1, 3, 768, 1024, dtype=torch.uint8)
    assert scorelens_arch._edge_pixels(rgb).shape == (1, 3, 384, 512)
    assert scorelens_arch._edge_pixels(rgb.transpose(-1, -2)).shape == (1, 3, 512, 384)


@pytest.mark.usefixtures('tiny_vision')
def test_base_resize(monkeypatch):
    monkeypatch.setattr(
        scorelens_arch, 'load_pretrained_network', lambda *args, **kwargs: None
    )
    with torch.random.fork_rng(devices=[]):
        model = scorelens_arch.ScoreLens()

    # Small, in-range and large images on the visual encoder's 32-pixel grid.
    for shape, expected in [
        ((384, 512), (416, 576)),
        ((512, 384), (576, 416)),
        ((480, 640), (480, 640)),
        ((768, 1024), (608, 832)),
        ((256, 256), (480, 480)),
    ]:
        rgb = torch.zeros(1, 3, *shape, dtype=torch.uint8)
        batch = model.processor(
            images=rgb, input_data_format='channels_first', return_tensors='pt'
        )
        _, h, w = batch['image_grid_thw'][0].tolist()
        assert (h * 16, w * 16) == expected
