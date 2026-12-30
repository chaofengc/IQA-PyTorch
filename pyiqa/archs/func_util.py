"""Shared tensor utilities for IQA architectures."""

import torch.nn.functional as F

from pyiqa.matlab_utils import exact_padding_2d


def extract_2d_patches(x, kernel, stride=1, dilation=1, padding='same'):
    """Extract 2D patches from a 4D tensor.

    Args:
        x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).
        kernel (int): Size of the kernel to be used for patch extraction.
        stride (int): Stride of the kernel. Default is 1.
        dilation (int): Dilation rate of the kernel. Default is 1.
        padding (str): Type of padding to be applied. Can be "same" or "none". Default is "same".

    Returns:
        torch.Tensor: Extracted patches tensor of shape (batch_size, num_patches, channels, kernel, kernel).
    """
    b, c, h, w = x.shape
    if padding != 'none':
        x = exact_padding_2d(x, kernel, stride, dilation, mode=padding)

    # Extract patches
    patches = F.unfold(x, kernel, dilation, stride=stride)
    b, _, pnum = patches.shape
    patches = patches.transpose(1, 2).reshape(b, pnum, c, kernel, kernel)
    return patches


def torch_cov(tensor, rowvar=True, bias=False):
    r"""Estimate a covariance matrix like ``np.cov``.

    Ref: https://gist.github.com/ModarTensai/5ab449acba9df1a26c12060240773110

    Args:
        tensor (torch.Tensor): Input data matrix.
        rowvar (bool): Treat each row as a variable when True, otherwise each column.
        bias (bool): Normalize by N instead of N - 1 when True.

    Returns:
        torch.Tensor: Covariance matrix of the input variables.
    """
    tensor = tensor if rowvar else tensor.transpose(-1, -2)
    tensor = tensor - tensor.mean(dim=-1, keepdim=True)
    factor = 1 / (tensor.shape[-1] - int(not bool(bias)))
    return factor * tensor @ tensor.transpose(-1, -2)
