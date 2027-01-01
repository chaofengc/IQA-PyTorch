r"""ZS-IQA metric.

@inproceedings{ghildyal2025zsiqa,
  title={Foundation Models Boost Low-Level Perceptual Similarity Metrics},
  author={Ghildyal, Abhijay and Barman, Nabajeet and Zadtootaghaj, Saman},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal
             Processing (ICASSP)},
  year={2025},
  url={https://arxiv.org/abs/2409.07650}
}

Reference implementation: https://github.com/abhijay9/ZS-IQA
The distribution distances (SKLD, JSD, WSD) follow:
https://github.com/Buka-Xing/Deep-network-based-distribution-measures-for-full-reference-image-quality-assessment

ZS-IQA needs no training on quality labels. It compares the token features of all
12 transformer blocks of a frozen ViT between the distorted and reference images.
Images are scored at native resolution with 224x224 sliding windows (stride 200),
and the window scores are averaged. As in the official code, inputs stay in
``[0, 1]`` without mean/std normalization. Lower is better.

Backbones:
    - ``dinov1``: DINO ViT-B/16 (default, recommended in the paper).
    - ``clip``: OpenAI CLIP ViT-B/32.

Distances: ``l2`` (default), ``cos``, ``skld``, ``jsd``, ``wsd`` and ``swd``.
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from pyiqa.archs import clip_api as clip
from pyiqa.utils.registry import ARCH_REGISTRY

WINDOW_SIZE = 224
STRIDE = 200
# Side of the square patches used by the distribution distances.
PATCH = 8


def window_starts(length: int) -> list:
    """Return window offsets along one side; the last window touches the border."""
    return [*range(0, length - WINDOW_SIZE, STRIDE), length - WINDOW_SIZE]


def l2_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean squared difference per layer, summed over layers."""
    return (x - y).square().mean(dim=(2, 3)).sum(dim=1)


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean token cosine distance per layer, summed over layers."""
    return (1 - F.cosine_similarity(x, y, dim=-1)).mean(dim=2).sum(dim=1)


def _to_columns(x: torch.Tensor) -> torch.Tensor:
    """Pad or crop the last two dims to multiples of 8, reshape to ``(B, 64, N)``."""
    h, w = x.shape[-2:]
    pad_h, pad_w = (round(s / PATCH) * PATCH - s for s in (h, w))
    return F.pad(x, (pad_w, 0, 0, pad_h)).reshape(x.shape[0], PATCH * PATCH, -1)


def _weighted_l2(x: torch.Tensor, y: torch.Tensor, div: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distance, down-weighted where the divergence is large."""
    weight = 1 / (torch.exp(-1 / (div + 10)).sqrt() * (div + 10) ** 2)
    return (x - y).square().sum(dim=1) * weight


def _compress(score: torch.Tensor) -> torch.Tensor:
    """Apply ``log(1 + score) ** 0.25`` with a finite gradient at zero."""
    return torch.log1p(score.clamp_min(1e-12)) ** 0.25


def _probabilities(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x, dim=1) + 1e-10


def _kl(log_q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    return F.kl_div(log_q, p, reduction='none').sum(dim=1)


def skld_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence plus a weighted Euclidean term."""
    x, y = _to_columns(x), _to_columns(y)
    p, q = _probabilities(x), _probabilities(y)
    div = (_kl(q.log(), p) + _kl(p.log(), q)) / 2
    return _compress((div + _weighted_l2(x, y, div)).mean(dim=1))


def jsd_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence."""
    p, q = _probabilities(_to_columns(x)), _probabilities(_to_columns(y))
    log_mean = ((p + q) / 2).log()
    return _compress(((_kl(log_mean, p) + _kl(log_mean, q)) / 2).mean(dim=1))


def _wasserstein_1d(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """1D Wasserstein distance of weights ``(N, n)`` on the positions ``0..n-1``.

    The weights need not sum to one; quantiles beyond the total weight map to the
    last position, as in ``ot.lp.wasserstein_1d`` used by the official code.
    """
    p_cdf, q_cdf = p.cumsum(dim=1).contiguous(), q.cumsum(dim=1).contiguous()
    levels = torch.cat([p_cdf, q_cdf], dim=1).sort(dim=1)[0]
    last = p.shape[1] - 1
    p_pos = torch.searchsorted(p_cdf.detach(), levels.detach()).clamp(max=last)
    q_pos = torch.searchsorted(q_cdf.detach(), levels.detach()).clamp(max=last)
    mass = torch.diff(levels, dim=1, prepend=torch.zeros_like(levels[:, :1]))
    return (mass * (p_pos - q_pos).abs()).sum(dim=1)


def wsd_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """1D Wasserstein distance plus a weighted Euclidean term."""
    scores = []
    # One window at a time, because the quantile functions need a lot of memory.
    for xi, yi in zip(_to_columns(x), _to_columns(y)):
        p, q = F.softmax(xi, dim=-1), F.softmax(yi, dim=-1)
        div = _wasserstein_1d(p.T, q.T)
        scores.append((div + _weighted_l2(xi[None], yi[None], div)).mean())
    return _compress(torch.stack(scores))


def swd_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Sliced Wasserstein distance over layers.

    The official code draws new random projections for every window. They are fixed
    here, so that scores are reproducible.
    """
    layers = x.shape[1]
    generator = torch.Generator().manual_seed(0)
    directions = torch.randn(layers, layers, generator=generator)
    directions = F.normalize(directions, dim=1).to(x)

    def project(feats):
        return torch.einsum('bln,ml->bmn', feats.flatten(2), directions).sort(dim=2)[0]

    return (project(x) - project(y)).square().mean(dim=1).sum(dim=1)


DISTANCES = {
    'l2': l2_distance,
    'cos': cosine_distance,
    'skld': skld_distance,
    'jsd': jsd_distance,
    'wsd': wsd_distance,
    'swd': swd_distance,
}


@ARCH_REGISTRY.register()
class ZSIQA(nn.Module):
    """ZS-IQA full-reference metric.

    Args:
        backbone: Feature extractor, ``'dinov1'`` or ``'clip'``.
        distance: Feature distance, one of ``'l2'``, ``'cos'``, ``'skld'``,
            ``'jsd'``, ``'wsd'`` and ``'swd'``.
        batch_size: Maximum number of 224x224 window pairs encoded at once.
        pretrained: Whether to load the pretrained DINO weights. CLIP is always
            pretrained.
    """

    def __init__(
        self,
        backbone: str = 'dinov1',
        distance: str = 'l2',
        batch_size: int = 16,
        pretrained: bool = True,
    ) -> None:
        """Build the frozen backbone and select the distance.

        Args:
            backbone (str): Feature extractor, ``'dinov1'`` or ``'clip'``.
            distance (str): Feature distance, a key of ``DISTANCES``.
            batch_size (int): Maximum number of window pairs encoded at once.
            pretrained (bool): Whether to load the pretrained DINO weights.
        """
        super().__init__()
        if distance not in DISTANCES:
            raise ValueError(
                f'Unknown ZS-IQA distance {distance!r}; choose from {list(DISTANCES)}.'
            )
        self.backbone = backbone
        self.distance = DISTANCES[distance]
        self.batch_size = batch_size

        if backbone == 'dinov1':
            self.model = timm.create_model(
                'vit_base_patch16_224.dino', pretrained=pretrained, num_classes=0
            )
        elif backbone == 'clip':
            self.model = clip.load('ViT-B/32', device='cpu')[0].visual.float()
        else:
            raise ValueError(
                f"Unknown ZS-IQA backbone {backbone!r}; choose from ['dinov1', 'clip']."
            )
        self.model.requires_grad_(False)
        self.eval()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the token features of all blocks, ``(B, layers, tokens, dim)``."""
        model = self.model
        feats = []
        if self.backbone == 'dinov1':
            x = model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(x))))
            for block in model.blocks:
                x = block(x)
                feats.append(x)
        else:
            x = model.conv1(x).flatten(2).transpose(1, 2)
            cls = model.class_embedding.expand(x.shape[0], 1, -1)
            x = model.ln_pre(torch.cat([cls, x], dim=1) + model.positional_embedding)
            x = x.transpose(0, 1)  # CLIP blocks take (tokens, batch, dim)
            for block in model.transformer.resblocks:
                x = block(x)
                feats.append(x.transpose(0, 1))
        return torch.stack(feats, dim=1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute the feature distance.

        Args:
            x: Distorted images, ``(N, 3, H, W)`` in ``[0, 1]``.
            y: Reference images with the same shape. Images with a side below 224
                are upsampled first.

        Returns:
            Tensor of shape ``(N,)``; lower is better.
        """
        if x.shape != y.shape:
            raise ValueError(
                f'ZS-IQA needs images of equal size, got {tuple(x.shape)} and {tuple(y.shape)}.'
            )
        n, _, h, w = x.shape
        pair = torch.cat([x, y]).expand(-1, 3, -1, -1)
        if min(h, w) < WINDOW_SIZE:
            scale = WINDOW_SIZE / min(h, w)
            h, w = (max(WINDOW_SIZE, round(s * scale)) for s in (h, w))
            pair = F.interpolate(pair, (h, w), mode='bilinear', align_corners=False)

        windows = [(i, j) for i in window_starts(h) for j in window_starts(w)]
        x, y = (
            torch.cat(
                [im[..., i : i + WINDOW_SIZE, j : j + WINDOW_SIZE] for i, j in windows]
            )
            for im in pair.split(n)
        )
        scores = []
        for xb, yb in zip(x.split(self.batch_size), y.split(self.batch_size)):
            feats_x, feats_y = self.encode(torch.cat([xb, yb])).chunk(2)
            # FP16 cannot represent the probability and gradient safeguards.
            scores.append(self.distance(feats_x.float(), feats_y.float()))
        return torch.cat(scores).view(len(windows), n).mean(dim=0)
