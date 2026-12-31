r"""NOVA (Non-aligned View Assessment) metric introduced in Ghildyal et al. (2026).

@inproceedings{ghildyal2026nova,
  title={Non-Aligned Reference Image Quality Assessment for Novel View Synthesis},
  author={Ghildyal, Abhijay and Sureddi, Rajesh and Barman, Nabajeet and
          Zadtootaghaj, Saman and Bovik, Alan C.},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of
             Computer Vision (WACV)},
  year={2026},
  url={https://arxiv.org/abs/2511.08155}
}

Reference implementation: https://github.com/stootaghaj/NOVA

NOVA is a DINOv2-B/14 encoder fine-tuned with LoRA (merged into the backbone
for inference) using supervised contrastive learning on localized distortions.
Both images are resized to 518x518 and encoded; the embedding is the mean of
all output tokens of ``forward_features``. The score is the cosine distance

    NOVA(x, y) = 1 - cos(e(x), e(y))

between the distorted / synthesized view ``x`` and the reference ``y``. The
reference does not need to be pixel-aligned with ``x``: a nearby view of the
same scene works, and ``x`` and ``y`` may have different resolutions.
Lower is better.

Checkpoints:
    - ``nvs``: fine-tuned on real novel view synthesis artifacts (recommended).
    - ``baseline``: trained on synthetic distortions only; reproduces the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from huggingface_hub import hf_hub_url

from pyiqa.utils.registry import ARCH_REGISTRY
from pyiqa.utils.download_util import load_file_from_url
from pyiqa.archs.arch_util import clean_state_dict
from pyiqa.archs.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

default_model_urls = {
    'nvs': hf_hub_url('abhijay/NOVA', 'NOVA_NVS-d141bf14.pth'),
    'baseline': hf_hub_url('abhijay/NOVA', 'NOVA_baseline-6496f507.pth'),
}

ENCODER_NAME = 'vit_base_patch14_dinov2.lvd142m'


def extract_backbone_state_dict(checkpoint: dict) -> dict:
    """Return the fine-tuned DINOv2 backbone weights from a NOVA checkpoint.

    Handles the three layouts in use:
        - plain backbone state dict (pyiqa-hosted weights);
        - ``{'base': state_dict, 'embedding_head': ..., ...}`` (official baseline);
        - flat ``{'base.*': ..., 'base_frozen.*': ...}`` (official NVS), where
          ``base_frozen`` is the frozen DINOv2 copy used only during training.
    """
    if isinstance(checkpoint.get('base'), dict):
        checkpoint = checkpoint['base']
    elif any(k.startswith('base.') for k in checkpoint):
        checkpoint = {
            k[len('base.') :]: v for k, v in checkpoint.items() if k.startswith('base.')
        }
    return clean_state_dict(checkpoint)


@ARCH_REGISTRY.register()
class NOVA(nn.Module):
    """NOVA full-reference (aligned or non-aligned) IQA metric.

    Set ``HF_ENDPOINT`` before starting Python to change the default
    checkpoint host.

    Args:
        variant: Checkpoint to load, ``'nvs'`` or ``'baseline'``.
        input_size: Square side length both images are resized to.
        pretrained: Whether to load the NOVA checkpoint.
        pretrained_model_path: Optional local path or URL overriding the default
            checkpoint. Accepts a plain backbone state dict or the official
            checkpoint format with a ``'base'`` key.
    """

    def __init__(
        self,
        variant: str = 'nvs',
        input_size: int = 518,
        pretrained: bool = True,
        pretrained_model_path: str = None,
    ) -> None:
        """Initialize the NOVA metric and load the backbone weights.

        Args:
            variant: Checkpoint to load, ``'nvs'`` or ``'baseline'``.
            input_size: Square side length both images are resized to.
            pretrained: Whether to load the NOVA checkpoint.
            pretrained_model_path: Optional local path or URL overriding the
                default checkpoint.
        """
        super().__init__()
        if variant not in default_model_urls:
            raise ValueError(
                f'Unknown NOVA variant {variant!r}; choose from {list(default_model_urls)}.'
            )
        self.input_size = input_size

        # All backbone weights come from the NOVA checkpoint, so the original
        # DINOv2 weights are not downloaded.
        self.base = timm.create_model(ENCODER_NAME, pretrained=False, num_classes=0)

        self.register_buffer(
            'mean', torch.tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)
        )
        self.register_buffer('std', torch.tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1))

        if pretrained_model_path is None and pretrained:
            pretrained_model_path = default_model_urls[variant]
        if pretrained_model_path is not None:
            self._load_checkpoint(pretrained_model_path)

        self.eval()

    def _load_checkpoint(self, model_path: str) -> None:
        """Load backbone weights from a NOVA checkpoint (official or plain format)."""
        if model_path.startswith(('https://', 'http://')):
            model_path = load_file_from_url(model_path)
        print(f'Loading pretrained model {self.__class__.__name__} from {model_path}')
        state_dict = torch.load(model_path, map_location='cpu', weights_only=False)
        self.base.load_state_dict(extract_backbone_state_dict(state_dict), strict=True)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Encode an RGB batch in ``[0, 1]`` into mean-pooled token embeddings."""
        x = F.interpolate(
            x,
            size=(self.input_size, self.input_size),
            mode='bilinear',
            align_corners=False,
            antialias=True,
        )
        x = (x - self.mean) / self.std
        feat = self.base.forward_features(x)
        return feat.mean(dim=1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute the NOVA cosine distance.

        Args:
            x: Distorted / synthesized images, ``(N, 3, H, W)`` in ``[0, 1]``.
            y: Reference images, ``(N, 3, H', W')`` in ``[0, 1]``. They may be
                non-aligned views and may differ in size from ``x``.

        Returns:
            Tensor of shape ``(N,)``; lower is better.
        """
        emb_x = self.get_embedding(x)
        emb_y = self.get_embedding(y)
        return 1 - F.cosine_similarity(emb_x, emb_y, dim=-1)
