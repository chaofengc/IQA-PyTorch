r"""LAR-IQA metric.

@inproceedings{avanaki2024lar,
  title={LAR-IQA: A Lightweight, Accurate, and Robust No-Reference Image Quality
         Assessment Model},
  author={Avanaki, Nasim Jamshidi and Ghildyal, Abhijay and Barman, Nabajeet and
          Zadtootaghaj, Saman},
  booktitle={European Conference on Computer Vision (ECCV) Workshops},
  year={2024},
  url={https://arxiv.org/abs/2408.17057}
}

Reference implementation: https://github.com/nasimjamshidi/LAR-IQA
KAN layers are adapted from: https://github.com/Blealtan/efficient-kan

LAR-IQA is a lightweight dual-branch no-reference model. Both branches are
MobileNetV3-Large encoders: the authentic branch sees the whole image resized to
384x384, and the synthetic branch sees a 1280x1280 center crop at native
resolution. Images smaller than the crop are zero-padded, as in the official code.
Higher is better.

Checkpoints (both trained on UHD-IQA for the ECCV 2024 AIM challenge):
    - ``kan``: Kolmogorov-Arnold Network quality head (default).
    - ``mlp``: MLP quality head.
"""

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from huggingface_hub import hf_hub_url

from pyiqa.archs.arch_util import load_pretrained_network
from pyiqa.archs.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from pyiqa.utils.registry import ARCH_REGISTRY

default_model_urls = {
    'kan': hf_hub_url('abhijay/LAR-IQA', 'LAR-IQA_KAN-70c243d7.pth'),
    'mlp': hf_hub_url('abhijay/LAR-IQA', 'LAR-IQA_MLP-68116e2d.pth'),
}

ENCODER_NAME = 'mobilenetv3_large_100.ra_in1k'


class KANLinear(nn.Module):
    """KAN layer: a SiLU base term plus a learnable B-spline per edge.

    Args:
        in_features: Number of input features.
        out_features: Number of output features.
        grid_size: Number of spline intervals on ``[-1, 1]``.
        spline_order: Order of the B-splines.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
    ) -> None:
        """Initialize the base linear term and the per-edge B-spline parameters.

        Args:
            in_features (int): Number of input features.
            out_features (int): Number of output features.
            grid_size (int): Number of spline intervals on ``[-1, 1]``.
            spline_order (int): Order of the B-splines.
        """
        super().__init__()
        self.spline_order = spline_order

        knots = torch.arange(-spline_order, grid_size + spline_order + 1)
        grid = knots * (2 / grid_size) - 1
        self.register_buffer('grid', grid.expand(in_features, -1).contiguous())

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))

        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5))
        # The original fits the coefficients to small random noise by least
        # squares; drawing them directly is enough when training from scratch.
        nn.init.normal_(self.spline_weight, std=0.1 / grid_size)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Return B-spline bases of shape ``(N, in_features, grid_size + spline_order)``."""
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            left = (x - grid[:, : -(k + 1)]) / (grid[:, k:-1] - grid[:, : -(k + 1)])
            right = (grid[:, k + 1 :] - x) / (grid[:, k + 1 :] - grid[:, 1:-k])
            bases = left * bases[:, :, :-1] + right * bases[:, :, 1:]
        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(N, in_features)`` to ``(N, out_features)``."""
        spline_weight = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        base_output = F.linear(F.silu(x), self.base_weight)
        spline_output = F.linear(self.b_splines(x).flatten(1), spline_weight.flatten(1))
        return base_output + spline_output


class KAN(nn.Module):
    """Stack of :class:`KANLinear` layers with the given feature sizes."""

    def __init__(self, layers_hidden: list) -> None:
        """Build one ``KANLinear`` layer between consecutive feature sizes.

        Args:
            layers_hidden (list[int]): Feature size of each layer, including input and output.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            KANLinear(i, o) for i, o in zip(layers_hidden, layers_hidden[1:])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply all layers in order."""
        for layer in self.layers:
            x = layer(x)
        return x


@ARCH_REGISTRY.register()
class LARIQA(nn.Module):
    """LAR-IQA no-reference metric.

    Args:
        head: Quality head and matching checkpoint, ``'kan'`` or ``'mlp'``.
        authentic_size: Square side length the authentic branch input is resized to.
        synthetic_size: Side length of the synthetic branch center crop.
        pretrained: Whether to load the LAR-IQA checkpoint.
        pretrained_model_path: Optional local path or URL overriding the default
            checkpoint.
    """

    def __init__(
        self,
        head: str = 'kan',
        authentic_size: int = 384,
        synthetic_size: int = 1280,
        pretrained: bool = True,
        pretrained_model_path: str = None,
    ) -> None:
        """Build the two MobileNetV3 branches and the quality head.

        Args:
            head (str): Quality head and matching checkpoint, ``'kan'`` or ``'mlp'``.
            authentic_size (int): Square side length the authentic branch input is
                resized to.
            synthetic_size (int): Side length of the synthetic branch center crop.
            pretrained (bool): Whether to load the LAR-IQA checkpoint.
            pretrained_model_path (str, optional): Local path or URL overriding the
                default checkpoint.
        """
        super().__init__()
        if head not in default_model_urls:
            raise ValueError(
                f'Unknown LAR-IQA head {head!r}; choose from {list(default_model_urls)}.'
            )
        self.head_type = head
        self.authentic_size = authentic_size
        self.synthetic_size = synthetic_size

        # Module names, including the spelling of ``syntetic``, follow the
        # official checkpoints. These also contain the encoder weights, so the
        # ImageNet weights are not downloaded.
        self.authentic = timm.create_model(ENCODER_NAME, pretrained=False)
        self.syntetic = timm.create_model(ENCODER_NAME, pretrained=False)
        if head == 'kan':
            self.aut_dw = KAN([1000, 512])
            self.syn_dw = KAN([1000, 512])
            self.head = KAN([1024, 1])
        else:
            self.aut_up = nn.Linear(1000, 3100)
            self.syn_up = nn.Linear(1000, 3100)
            self.aut_dw = nn.Linear(3100, 512)
            self.syn_dw = nn.Linear(3100, 512)
            self.head = nn.Linear(1024, 1)

        # Not persistent, so that official checkpoints load strictly.
        self.register_buffer(
            'mean',
            torch.tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            'std',
            torch.tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1),
            persistent=False,
        )

        if pretrained_model_path is None and pretrained:
            pretrained_model_path = default_model_urls[head]
        if pretrained_model_path is not None:
            load_pretrained_network(
                self, pretrained_model_path, strict=True, weight_keys=None
            )

        self.eval()

    def preprocess(self, x: torch.Tensor) -> tuple:
        """Return the normalized authentic and synthetic branch inputs."""
        authentic = F.interpolate(
            x,
            size=(self.authentic_size, self.authentic_size),
            mode='bilinear',
            align_corners=False,
            antialias=True,
        )
        # Pads with zeros before normalization when the image is too small.
        synthetic = TF.center_crop(x, [self.synthetic_size, self.synthetic_size])
        return (authentic - self.mean) / self.std, (synthetic - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict image quality.

        Args:
            x: RGB images, ``(N, 3, H, W)`` in ``[0, 1]``.

        Returns:
            Tensor of shape ``(N, 1)``; higher is better.
        """
        authentic, synthetic = self.preprocess(x)
        authentic = self.authentic(authentic)
        synthetic = self.syntetic(synthetic)

        if self.head_type == 'kan':
            authentic = self.aut_dw(authentic)
            synthetic = self.syn_dw(synthetic)
        else:
            authentic = F.relu(self.aut_dw(F.relu(self.aut_up(F.relu(authentic)))))
            synthetic = F.relu(self.syn_dw(F.relu(self.syn_up(F.relu(synthetic)))))

        return self.head(torch.cat([authentic, synthetic], dim=1))
