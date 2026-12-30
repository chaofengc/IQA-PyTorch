r"""Gradient Magnitude Similarity Deviation (GMSD) metric.

@article{xue2013gmsd,
  title={Gradient magnitude similarity deviation: A highly efficient perceptual image quality index},
  author={Xue, Wufeng and Zhang, Lei and Mou, Xuanqin and Bovik, Alan C},
  journal={IEEE transactions on image processing},
  volume={23},
  number={2},
  pages={684--695},
  year={2013},
  publisher={IEEE}
}

Created by: https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/GMSD.py

Modified by: Jiadi Mo (https://github.com/JiadiMo)

Refer to:
    Matlab code from https://www4.comp.polyu.edu.hk/~cslzhang/IQA/GMSD/GMSD.m;

"""

import torch
from torch import nn
from torch.nn import functional as F

from pyiqa.matlab_utils.statistics import gradient_magnitude, preprocess_rgb, similarity
from pyiqa.utils.registry import ARCH_REGISTRY


def gmsd(
    x: torch.Tensor,
    y: torch.Tensor,
    T: int = 170,
    channels: int = 3,
    test_y_channel: bool = True,
) -> torch.Tensor:
    r"""Compute Gradient Magnitude Similarity Deviation for a batch of images.

    Args:
        x (torch.Tensor): A distortion tensor. Shape :math:`(N, C, H, W)`.
        y (torch.Tensor): A reference tensor. Shape :math:`(N, C, H, W)`.
        T (int): A positive constant that supplies numerical stability.
        channels (int): Number of channels.
        test_y_channel (bool): Whether to use the Y channel on YCbCr.

    Returns:
        torch.Tensor: GMSD scores, one per image in the batch.
    """
    if test_y_channel:
        x = preprocess_rgb(x, True, 255)
        y = preprocess_rgb(y, True, 255)
    else:
        x = x * 255.0
        y = y * 255.0

    # GMSD uses valid 2x2 windows and drops incomplete trailing blocks.
    x = F.avg_pool2d(x, 2)
    y = F.avg_pool2d(y, 2)
    gx = gradient_magnitude(x, prewitt=True, eps=1e-12)
    gy = gradient_magnitude(y, prewitt=True, eps=1e-12)
    quality_map = similarity(gx, gy, T)
    return quality_map.flatten(1).std(dim=1)


@ARCH_REGISTRY.register()
class GMSD(nn.Module):
    r"""Gradient Magnitude Similarity Deviation Metric.

    Args:
        - channels: Number of channels.
        - test_y_channel: bool, whether to use y channel on ycbcr.
    Reference:
        Xue, Wufeng, Lei Zhang, Xuanqin Mou, and Alan C. Bovik.
        "Gradient magnitude similarity deviation: A highly efficient
        perceptual image quality index." IEEE Transactions on Image
        Processing 23, no. 2 (2013): 684-695.
    """

    def __init__(self, channels: int = 3, test_y_channel: bool = True) -> None:
        """Set the expected channel count and luminance conversion behavior.

        Args:
            channels (int): Number of image channels processed by GMSD.
            test_y_channel (bool): Convert three-channel input to luminance
                before calculating gradient similarity.
        """
        super(GMSD, self).__init__()
        self.channels = channels
        self.test_y_channel = test_y_channel

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r"""Compute GMSD scores for distorted and reference image batches.

        Args:
            x (torch.Tensor): A distortion tensor. Shape :math:`(N, C, H, W)`.
            y (torch.Tensor): A reference tensor. Shape :math:`(N, C, H, W)`.
                Order of input is important.

        Returns:
            torch.Tensor: GMSD scores, one per image in the batch.
        """
        assert x.shape == y.shape, (
            f'Input and reference images should have the same shape, but got {x.shape} and {y.shape}'
        )
        score = gmsd(x, y, channels=self.channels, test_y_channel=self.test_y_channel)

        return score
