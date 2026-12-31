"""ScoreLens: Unified Image Scoring via Domain Conditioning (arXiv:2612.18041).

Inference adapted from https://github.com/Ray2627/ScoreLens.
"""

import math
from contextvars import ContextVar

import torch
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from pyiqa.archs.arch_util import get_url_from_name, load_pretrained_network
from pyiqa.utils.registry import ARCH_REGISTRY

default_model_urls = {
    'base': get_url_from_name('scorelens-3a653691.pth'),
    'edge_t': get_url_from_name('scorelens_edge_t-723d39fb.pth'),
}

_DOMAINS = ('tad66k', 'ava', 'flickr', 'koniq', 'spaq', 'kadid')
_BINS = 51
_PROMPT = ContextVar('scorelens_prompt')
_VISION = dict(
    depth=24,
    hidden_size=1024,
    intermediate_size=4096,
    num_heads=16,
    out_hidden_size=2048,
    num_position_embeddings=2304,
    patch_size=16,
    temporal_patch_size=2,
    spatial_merge_size=2,
    deepstack_visual_indexes=[],
)


def _inject_prompt(_module, args):
    """Apply FiLM to patch tokens after positional encoding."""
    tokens = args[0]
    prompt, prefix = _PROMPT.get()
    gamma, beta = prompt.float().chunk(2)
    patches = tokens[:, prefix:] if prefix else tokens
    values = (patches.float() * (1 + gamma) + beta).to(tokens.dtype)
    if prefix:
        values = torch.cat((tokens[:, :prefix], values), dim=1)
    return (values, *args[1:])


def _grid_size(height, width, max_pixels):
    """Fit the image to a 32-pixel grid using the given pixel budget."""
    tiles = max_pixels // 32**2
    h = min(tiles, max(1, math.isqrt(tiles * height // width)))
    w = min(tiles // h, max(1, math.isqrt(tiles * width // height)))
    return h * 32, w * 32


def _edge_pixels(rgb):
    """Use the original PIL bicubic resize on a 32-pixel grid up to 448² pixels."""
    size = _grid_size(*rgb.shape[-2:], 448**2)
    return torch.stack(
        [
            TF.to_tensor(TF.resize(TF.to_pil_image(im), size, InterpolationMode.BICUBIC))
            for im in rgb
        ]
    )


@ARCH_REGISTRY.register()
class ScoreLens(nn.Module):
    """Score RGB or grayscale batches on a 1–10 scale, higher is better.

    Args:
        domain: Rating domain. One of koniq, spaq, kadid, ava, tad66k or flickr.
        variant: Select 'base' (ScoreLens) or 'edge_t' (ScoreLens-Edge-T).
        pretrained_model_path: Optional local .pth file for the selected variant.
    """

    def __init__(self, domain='koniq', variant='base', pretrained_model_path=None):
        super().__init__()
        if domain not in _DOMAINS:
            raise ValueError(
                f'Expected a ScoreLens domain in {_DOMAINS}, got {domain!r}'
            )
        if variant not in default_model_urls:
            raise ValueError(f'Unknown ScoreLens variant: {variant!r}')
        self.domain = domain
        self.variant = variant
        if variant == 'edge_t':
            import timm

            if not timm.is_model('vit_pe_core_tiny_patch16_384'):
                raise ImportError('ScoreLens-Edge-T requires timm with PE-Core support.')

            net = timm.create_model(
                'vit_pe_core_tiny_patch16_384.fb',
                pretrained=False,
                dynamic_img_size=True,
            )
            self.backbone = net
            self.prefix = net.num_prefix_tokens
            for key in ('mean', 'std'):
                value = torch.tensor(net.pretrained_cfg[key]).view(1, 3, 1, 1)
                self.register_buffer(key, value, persistent=False)
            self.domain_embedding = nn.Embedding(len(_DOMAINS), 2 * net.num_features)
            self.score_head = nn.Linear(net.num_classes, _BINS)
        else:
            self._init_base()
            self.prefix = 0

        path = pretrained_model_path or default_model_urls[variant]
        load_pretrained_network(self, str(path), strict=True)
        self.backbone.blocks[0].register_forward_pre_hook(_inject_prompt)
        self.requires_grad_(False)
        self.eval()

    def _init_base(self):
        from transformers import Qwen2VLImageProcessor
        from transformers.models.qwen3_vl.configuration_qwen3_vl import (
            Qwen3VLVisionConfig,
        )
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

        vision = Qwen3VLVisionConfig(**_VISION)
        vision._attn_implementation = 'sdpa'
        self.processor = Qwen2VLImageProcessor(
            size={'shortest_edge': 480**2, 'longest_edge': 524288},
            patch_size=vision.patch_size,
            temporal_patch_size=vision.temporal_patch_size,
            merge_size=vision.spatial_merge_size,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
        )
        self.backbone = Qwen3VLVisionModel(vision).bfloat16()
        self.domain_embedding = nn.Embedding(len(_DOMAINS), 2 * vision.hidden_size)
        self.score_head = nn.Linear(vision.out_hidden_size, _BINS)

    def _logits(self, rgb):
        device = self.score_head.weight.device
        if self.variant == 'edge_t':
            pixels = _edge_pixels(rgb).to(device)
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported(),
            ):
                features = self.backbone((pixels - self.mean) / self.std)
                return self.score_head(features).float()

        batch = self.processor(
            images=rgb, input_data_format='channels_first', return_tensors='pt'
        ).to(device)
        output = self.backbone(batch['pixel_values'], grid_thw=batch['image_grid_thw'])
        tokens = output.pooler_output.reshape(
            rgb.shape[0], -1, self.score_head.in_features
        )
        return self.score_head(tokens.float().mean(dim=1)).float()

    @torch.no_grad()
    def forward(self, x, domain=None):
        """Return one score per image (N, 1) using one domain for the batch."""
        domain = self.domain if domain is None else domain
        if domain not in _DOMAINS:
            raise ValueError(
                f'Expected a ScoreLens domain in {_DOMAINS}, got {domain!r}'
            )

        rgb = x.expand(-1, 3, -1, -1).mul(255).round().clamp(0, 255).byte().cpu()
        prompt = self.domain_embedding.weight[_DOMAINS.index(domain)]
        token = _PROMPT.set((prompt, self.prefix))
        try:
            logits = self._logits(rgb)
        finally:
            _PROMPT.reset(token)
        centers = torch.linspace(1, 10, _BINS, device=logits.device)
        return (logits.softmax(-1) * centers).sum(dim=1, keepdim=True)
