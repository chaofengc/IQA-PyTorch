"""Tests for ZS-IQA windows, distances and input handling."""

import pytest
import torch

from pyiqa.archs.zs_iqa_arch import DISTANCES, ZSIQA, _wasserstein_1d, window_starts


@pytest.mark.parametrize(
    ('length', 'expected'),
    [(224, [0]), (225, [0, 1]), (424, [0, 200]), (512, [0, 200, 288])],
)
def test_window_starts(length, expected):
    """Test that windows cover the image and end at its border."""
    assert window_starts(length) == expected


@pytest.mark.parametrize('name', list(DISTANCES))
def test_distances(name):
    """Test symmetry, batch independence and gradients of each distance."""
    torch.manual_seed(0)
    x, y = torch.randn(2, 3, 12, 50, 64)
    distance = DISTANCES[name]
    score = distance(x, y)
    assert score.shape == (3,) and (score > 0).all()
    torch.testing.assert_close(score, distance(y, x))
    single = torch.cat([distance(x[i : i + 1], y[i : i + 1]) for i in range(3)])
    torch.testing.assert_close(score, single)
    # The fourth root in the distribution distances amplifies rounding errors.
    assert (distance(x, x) < 1e-2).all()
    for target in (y, x):
        inp = x.clone().requires_grad_()
        distance(inp, target).sum().backward()
        assert torch.isfinite(inp.grad).all()


def test_wasserstein_1d():
    """Test that moving all mass by k positions costs k."""
    p, q = torch.eye(8)[[0, 2]], torch.eye(8)[[3, 2]]
    torch.testing.assert_close(_wasserstein_1d(p, q), torch.tensor([3.0, 0.0]))


def test_window_scores_match_single_batch():
    """Test that splitting windows into batches and small inputs both work."""
    net = ZSIQA(pretrained=False, batch_size=32)
    x, y = torch.rand(2, 2, 3, 230, 260)
    with torch.no_grad():
        score = net(x, y)
        net.batch_size = 3
        torch.testing.assert_close(net(x, y), score)
        assert net(x[..., :64, :100], y[..., :64, :100]).shape == (2,)


def test_invalid_arguments():
    """Test that unknown options and mismatched sizes raise a ValueError."""
    with pytest.raises(ValueError, match='Unknown ZS-IQA distance'):
        ZSIQA(distance='l1', pretrained=False)
    with pytest.raises(ValueError, match='Unknown ZS-IQA backbone'):
        ZSIQA(backbone='vgg', pretrained=False)
    net = ZSIQA(pretrained=False)
    with pytest.raises(ValueError, match='equal size'):
        net(torch.rand(1, 3, 224, 224), torch.rand(1, 3, 224, 240))


@pytest.mark.parametrize('name', ['skld', 'jsd', 'wsd'])
def test_half_precision_features(name, monkeypatch):
    """FP16 features must give finite scores and gradients, even at equality."""
    monkeypatch.setattr(
        'timm.create_model', lambda *args, **kwargs: torch.nn.Identity()
    )
    net = ZSIQA(distance=name, pretrained=False)

    def encode(images):
        # Wide logits force some softmax probabilities to underflow in FP16.
        return (images[:, :1, :8, :8] * 40).half()

    monkeypatch.setattr(net, 'encode', encode)
    x = torch.linspace(0, 1, 8).repeat(1, 3, 224, 28)
    for target in (x, 1 - x):
        inp = x.clone().requires_grad_()
        score = net(inp, target)
        assert torch.isfinite(score).all()
        score.sum().backward()
        assert torch.isfinite(inp.grad).all()
