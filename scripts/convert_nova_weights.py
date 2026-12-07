"""Convert official NOVA checkpoints to plain backbone state dicts for pyiqa.

The official checkpoints (https://github.com/stootaghaj/NOVA, ``weights/*.pt``)
also carry training-only tensors (a frozen DINOv2 copy, projection and
segmentation heads). pyiqa only needs the fine-tuned backbone.

Usage:
    python scripts/convert_nova_weights.py NOVA/weights/NOVA_NVS.pt NOVA_NVS.pth
    python scripts/convert_nova_weights.py NOVA/weights/NOVA_baseline.pt NOVA_baseline.pth
"""

import sys

import torch

from pyiqa.archs.nova_arch import extract_backbone_state_dict


def main(src: str, dst: str) -> None:
    """Extract the backbone state dict from ``src`` and save it to ``dst``."""
    ckpt = torch.load(src, map_location='cpu', weights_only=False)
    state_dict = {
        k: v.contiguous() for k, v in extract_backbone_state_dict(ckpt).items()
    }
    torch.save(state_dict, dst)
    n_params = sum(v.numel() for v in state_dict.values())
    print(f'Saved {len(state_dict)} tensors ({n_params / 1e6:.1f}M params) to {dst}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
