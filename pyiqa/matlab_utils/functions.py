"""MATLAB-equivalent image processing utilities."""

import math
import numpy as np
import torch
import torch.nn.functional as F
from .padding import ExactPadding2d, to_2tuple, symm_pad


def fspecial(
    size=None, sigma=None, channels=1, filter_type='gaussian', dtype=torch.float32
):
    r"""Create a filter like MATLAB's ``fspecial``; only Gaussian is supported.

    Args:
        size (int or tuple): size of window
        sigma (float): sigma of gaussian
        channels (int): channels of output
        filter_type (str): Filter type; only 'gaussian' is supported.
        dtype (torch.dtype): Precision of the returned filter.

    Returns:
        torch.Tensor: Filter tensor of shape (channels, 1, H, W).
    """
    if filter_type == 'gaussian':
        shape = to_2tuple(size)
        m, n = [(ss - 1.0) / 2.0 for ss in shape]
        y, x = np.ogrid[-m : m + 1, -n : n + 1]
        h = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
        h[h < np.finfo(h.dtype).eps * h.max()] = 0
        sumh = h.sum()
        if sumh != 0:
            h /= sumh
        h = torch.from_numpy(h).to(dtype=dtype).repeat(channels, 1, 1, 1)
        return h
    else:
        raise NotImplementedError(
            f'Only support gaussian filter now, got {filter_type}'
        )


def conv2d(input, weight, bias=None, stride=1, padding='same', dilation=1, groups=1):
    """Compute a MATLAB-like 2D convolution with flipped weights.

    Args:
        input (tensor): (b, c, h, w)
        weight (tensor): (out_ch, in_ch, kh, kw), conv weight
        bias (bool or None): bias
        stride (int or tuple): conv stride
        padding (str): padding mode
        dilation (int): conv dilation
        groups (int): groups of conv

    Returns:
        torch.Tensor: Convolution output.
    """
    kernel_size = weight.shape[2:]
    pad_func = ExactPadding2d(kernel_size, stride, dilation, mode=padding)
    weight = torch.flip(weight, dims=(-1, -2))
    return F.conv2d(
        pad_func(input), weight, bias, stride, dilation=dilation, groups=groups
    )


def imfilter(input, weight, bias=None, stride=1, padding='same', dilation=1, groups=1):
    """Filter an input tensor like MATLAB's ``imfilter``.

    Args:
        input (tensor): (b, c, h, w) tensor to be filtered
        weight (tensor): (out_ch, in_ch, kh, kw) filter kernel
        bias (bool or None): bias
        stride (int or tuple): conv stride
        padding (str): padding mode
        dilation (int): dilation of conv
        groups (int): groups of conv

    Returns:
        torch.Tensor: Filtered tensor.
    """
    kernel_size = weight.shape[2:]
    pad_func = ExactPadding2d(kernel_size, stride, dilation, mode=padding)

    return F.conv2d(
        pad_func(input), weight, bias, stride, dilation=dilation, groups=groups
    )


def filter2(input, weight, shape='same'):
    """Filter an image with a kernel, like MATLAB's ``filter2``.

    Args:
        input (Tensor): Input tensor of shape (b, c, h, w).
        weight (Tensor): Filter kernel of shape (out_ch, in_ch, kh, kw).
        shape (str): Output shape mode, 'same' or 'valid'. Default: 'same'.

    Returns:
        Tensor: Filtered tensor.
    """
    if shape == 'same':
        return imfilter(input, weight, groups=input.shape[1])
    elif shape == 'valid':
        return F.conv2d(input, weight, stride=1, padding=0, groups=input.shape[1])
    else:
        raise NotImplementedError(f'Shape type {shape} is not implemented.')


def dct(x, norm=None):
    """Compute the Type-II Discrete Cosine Transform over the last dimension.

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    Args:
        x (torch.Tensor): the input signal
        norm (str, optional): the normalization, None or 'ortho'

    Return:
        torch.Tensor: the DCT-II of the signal over the last dimension
    """
    x_shape = x.shape
    N = x_shape[-1]
    x = x.contiguous().view(-1, N)

    v = torch.cat([x[:, ::2], x[:, 1::2].flip([1])], dim=-1)

    Vc = torch.view_as_real(torch.fft.fft(v, dim=-1))

    k = -torch.arange(N, dtype=x.dtype, device=x.device)[None, :] * np.pi / (2 * N)
    W_r = torch.cos(k)
    W_i = torch.sin(k)

    V = Vc[:, :, 0] * W_r - Vc[:, :, 1] * W_i

    if norm == 'ortho':
        V[:, 0] /= np.sqrt(N) * 2
        V[:, 1:] /= np.sqrt(N / 2) * 2

    V = 2 * V.view(*x_shape)

    return V


def dct2d(x, norm='ortho'):
    """Compute the 2D Type-II Discrete Cosine Transform.

    For the meaning of the parameter `norm`, see:
    https://docs.scipy.org/doc/scipy-0.14.0/reference/generated/scipy.fftpack.dct.html

    Args:
        x (torch.Tensor): the input signal
        norm (str, optional): the normalization, None or 'ortho'. Default: 'ortho'.

    Return:
        torch.Tensor: the DCT-II of the signal over the last 2 dimensions
    """
    X1 = dct(x, norm=norm)
    X2 = dct(X1.transpose(-1, -2), norm=norm)
    return X2.transpose(-1, -2)


def fitweibull(x, iters=50, eps=1e-2):
    """Fit a two-parameter Weibull distribution by maximum likelihood.

    Based on the `PyTorch Weibull fitting implementation
    <https://github.com/mlosch/python-weibullfit/blob/master/weibull/backend_pytorch.py>`_.

    Args:
        x: Batch of positive samples with shape ``(B, N)``.
        iters: Maximum number of iterations.
        eps: Convergence tolerance for the shape estimate.

    Returns:
        Shape and scale estimates. Zero-valued samples can produce NaNs.
    """
    ln_x = torch.log(x)
    k = 1.2 / torch.std(ln_x, dim=1, keepdim=True)
    k_t_1 = k

    for t in range(iters):
        # Partial derivative df/dk
        x_k = x ** k.repeat(1, x.shape[1])
        x_k_ln_x = x_k * ln_x
        ff = torch.sum(x_k_ln_x, dim=-1, keepdim=True)
        fg = torch.sum(x_k, dim=-1, keepdim=True)
        f1 = torch.mean(ln_x, dim=-1, keepdim=True)
        f = ff / fg - f1 - (1.0 / k)

        ff_prime = torch.sum(x_k_ln_x * ln_x, dim=-1, keepdim=True)
        fg_prime = ff
        f_prime = (ff_prime / fg - (ff / fg * fg_prime / fg)) + (1.0 / (k * k))

        # Newton-Raphson method k = k - f(k;x)/f'(k;x)
        k = k - f / f_prime
        error = torch.abs(k - k_t_1).max().item()
        if error < eps:
            break
        k_t_1 = k

    # Lambda (scale) can be calculated directly
    lam = torch.mean(x ** k.repeat(1, x.shape[1]), dim=-1, keepdim=True) ** (1.0 / k)

    return torch.cat((k, lam), dim=1)  # Shape (SC), Scale (FE)


def cov(tensor, rowvar=True, bias=False):
    r"""Estimate a covariance matrix like numpy's ``cov``.

    Ref: https://gist.github.com/ModarTensai/5ab449acba9df1a26c12060240773110

    Args:
        tensor (Tensor): Input tensor.
        rowvar (bool): If True, each row represents a variable; otherwise each column does. Default: True.
        bias (bool): Whether to use biased normalization. Default: False.

    Returns:
        Tensor: Covariance matrix.
    """
    tensor = tensor if rowvar else tensor.transpose(-1, -2)
    correction = int(not bias) if tensor.shape[-1] > 1 else 0
    return torch.cov(tensor, correction=correction)


def nancov(x):
    r"""Calculate nan-aware covariance for a batched tensor.

    Rows that contain any NaN value are removed before computing the covariance.

    Args:
        x (tensor): (B, row_num, feat_dim)

    Return:
        cov (tensor): (B, feat_dim, feat_dim)
    """
    assert len(x.shape) == 3, (
        f'Shape of input should be (batch_size, row_num, feat_dim), but got {x.shape}'
    )
    b, rownum, feat_dim = x.shape
    nan_mask = torch.isnan(x).any(dim=2, keepdim=True)
    cov_x = []
    for i in range(b):
        x_no_nan = x[i].masked_select(~nan_mask[i]).reshape(-1, feat_dim)
        cov_x.append(cov(x_no_nan, rowvar=False))
    return torch.stack(cov_x)


def nanmean(v, *args, inplace=False, **kwargs):
    r"""Nanmean same as matlab function: calculate mean values by removing all nan."""
    if not inplace:
        v = v.clone()
    is_nan = torch.isnan(v)
    v[is_nan] = 0
    return v.sum(*args, **kwargs) / (~is_nan).float().sum(*args, **kwargs)


def im2col(x, kernel, mode='sliding'):
    r"""Rearrange image patches into columns, like MATLAB's ``im2col``.

    Args:
        x (Tensor): shape (b, c, h, w)
        kernel (int): kernel size
        mode (string):
            - sliding (default): rearranges sliding image neighborhoods of kernel size into columns with no zero-padding
            - distinct: rearranges discrete image blocks of kernel size into columns, zero pad right and bottom if necessary
    Return:
        flatten patch (Tensor): (b, h * w / kernel **2, kernel * kernel)
    """
    b, c, h, w = x.shape
    kernel = to_2tuple(kernel)

    if mode == 'sliding':
        stride = 1
    elif mode == 'distinct':
        stride = kernel
        h2 = math.ceil(h / stride[0])
        w2 = math.ceil(w / stride[1])
        pad_row = (h2 - 1) * stride[0] + kernel[0] - h
        pad_col = (w2 - 1) * stride[1] + kernel[1] - w
        x = F.pad(x, (0, pad_col, 0, pad_row))
    else:
        raise NotImplementedError(f'Type {mode} is not implemented yet.')

    patches = F.unfold(x, kernel, dilation=1, stride=stride)
    b, _, pnum = patches.shape
    patches = patches.transpose(1, 2).reshape(b, pnum, -1)
    return patches


def blockproc(
    x, kernel, fun, border_size=None, pad_partial=False, pad_method='zero', **func_args
):
    r"""Process image blocks with a function, like MATLAB's ``blockproc``.

    Difference:
        - Partial blocks is discarded (if exist) for fast GPU process.

    Args:
        x (tensor): shape (b, c, h, w)
        kernel (int or tuple): block size
        fun (function): function to process each block
        border_size (int or tuple): border pixels to each block
        pad_partial (bool): pad partial blocks to make them full-sized, default False
        pad_method (str): [zero, replicate, symmetric] how to pad partial block when pad_partial is set True
        **func_args: additional keyword arguments forwarded to ``fun``

    Return:
        results (tensor): concatenated results of each block
    """
    assert len(x.shape) == 4, f'Shape of input has to be (b, c, h, w) but got {x.shape}'
    kernel = to_2tuple(kernel)
    if pad_partial:
        b, c, h, w = x.shape
        stride = kernel
        h2 = math.ceil(h / stride[0])
        w2 = math.ceil(w / stride[1])
        pad_row = (h2 - 1) * stride[0] + kernel[0] - h
        pad_col = (w2 - 1) * stride[1] + kernel[1] - w
        padding = (0, pad_col, 0, pad_row)
        if pad_method == 'zero':
            x = F.pad(x, padding, mode='constant')
        elif pad_method == 'symmetric':
            x = symm_pad(x, padding)
        else:
            x = F.pad(x, padding, mode=pad_method)

    if border_size is not None:
        raise NotImplementedError('Blockproc with border is not implemented yet')
    else:
        b, c, h, w = x.shape
        block_size_h, block_size_w = kernel
        num_block_h = math.floor(h / block_size_h)
        num_block_w = math.floor(w / block_size_w)

        # extract blocks in (row, column) manner, i.e., stored with column first
        blocks = F.unfold(x, kernel, stride=kernel)
        blocks = blocks.reshape(b, c, *kernel, num_block_h, num_block_w)
        blocks = blocks.permute(5, 4, 0, 1, 2, 3).reshape(
            num_block_h * num_block_w * b, c, *kernel
        )

        results = fun(blocks, **func_args)
        results = results.reshape(
            num_block_h * num_block_w, b, *results.shape[1:]
        ).transpose(0, 1)
        return results


def block_dct2(blocks):
    """Orthonormal dct2 for batches of small square blocks using matrix products."""
    n = blocks.size(-1)
    k = torch.arange(n, dtype=torch.float64)
    basis = torch.cos((math.pi / n) * k[:, None] * (k + 0.5)) * math.sqrt(2 / n)
    basis[0] /= math.sqrt(2)
    basis = basis.to(blocks)
    return basis @ blocks @ basis.T


def diff_round(x: torch.Tensor) -> torch.Tensor:
    r"""Differentiable round."""
    return x - x.detach() + x.round()


def matlab_gray(x):
    """Convert normalized RGB or gray inputs to MATLAB uint8 luminance (0–255)."""
    if x.shape[1] == 3:
        weights = x.new_tensor([0.298936021293775, 0.587043074451121, 0.114020904255103])
        x = ((x * 255) * weights.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
    elif x.shape[1] == 1:
        x = x * 255
    else:
        raise ValueError('Expected a grayscale or RGB image.')
    return diff_round(x)


def padded_blocks(x, size, border=0):
    """MATLAB blkproc with zero-padded partial blocks and optional halo."""
    h, w = x.shape[-2:]
    x = F.pad(x, (border, border + (-w) % size, border, border + (-h) % size))
    width = size + 2 * border
    return x.unfold(2, width, size).unfold(3, width, size).flatten(1, 3)
