r"""SSIM, MS-SSIM, CW-SSIM Metric.

Created by:
- https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/SSIM.py
- https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/MS_SSIM.py
- https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/CW_SSIM.py

Modified by: Jiadi Mo (https://github.com/JiadiMo)

Refer to:
    - Official SSIM matlab code from https://www.cns.nyu.edu/~lcv/ssim/;
    - PIQ from https://github.com/photosynthesis-team/piq;
    - BasicSR from https://github.com/xinntao/BasicSR/blob/master/basicsr/metrics/psnr_ssim.py;
    - Official MS-SSIM matlab code from https://ece.uwaterloo.ca/~z70wang/research/iwssim/msssim.zip;
    - Official CW-SSIM matlab code from
    https://www.mathworks.com/matlabcentral/mlc-downloads/downloads/submissions/43017/versions/1/download/zip;

"""

import numpy as np
import torch
import torch.nn.functional as F

from pyiqa.matlab_utils import SCFpyr_PyTorch, filter2, fspecial, math_util
from pyiqa.matlab_utils.statistics import preprocess_rgb
from pyiqa.utils.color_util import to_y_channel
from pyiqa.utils.registry import ARCH_REGISTRY


def ssim(
    X,
    Y,
    win=None,
    get_ssim_map=False,
    get_cs=False,
    get_weight=False,
    downsample=False,
    data_range=1.0,
    nonnegative=True,
):
    """Compute single-scale SSIM or return a requested intermediate map.

    Args:
        X (torch.Tensor): First image batch shaped ``(N, C, H, W)``.
        Y (torch.Tensor): Second image batch with matching shape.
        win (torch.Tensor, optional): Spatial SSIM window. Defaults to an
            11x11 Gaussian window.
        get_ssim_map (bool): Return the per-pixel SSIM map instead of averages.
        nonnegative (bool): Clamp negative contrast-structure values unless disabled.
        get_cs (bool): Return per-image SSIM and contrast-structure averages.
        get_weight (bool): Return the SSIM map and local variance weights.
        downsample (bool): Apply the implementation's size-dependent average
            pooling before local statistics.
        data_range (float): Maximum signal value used for the SSIM constants.

    Returns:
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]: Per-image SSIM by
        default, or the map/auxiliary outputs selected by the flags.
    """
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    # Averagepool image if the size is large enough
    f = max(1, round(min(X.size()[-2:]) / 256))
    # Downsample operation is used in official matlab code
    if (f > 1) and downsample:
        X = F.avg_pool2d(X, kernel_size=f)
        Y = F.avg_pool2d(Y, kernel_size=f)

    if win is None:
        # The default Gaussian window is separable, so filter rows then columns
        # with 1-D taps whose outer product keeps the sum of the 2-D window.
        win = fspecial(11, 1.5).to(X)[0, 0]
        taps = (win.sum(1) / win.sum().sqrt()).tolist()

        def valid_filter(x, dim):
            size = x.shape[dim] - len(taps) + 1
            out = x.narrow(dim, 0, size) * taps[0]
            for i, tap in enumerate(taps[1:], 1):
                out.add_(x.narrow(dim, i, size), alpha=tap)
            return out

        # Filter all local moments together in one pass.
        moments = torch.stack([X, Y, X * X, Y * Y, X * Y], dim=1)
        mu1, mu2, mu11, mu22, mu12 = valid_filter(
            valid_filter(moments, -1), -2
        ).unbind(1)
    else:
        mu1 = filter2(X, win, 'valid')
        mu2 = filter2(Y, win, 'valid')
        mu11 = filter2(X * X, win, 'valid')
        mu22 = filter2(Y * Y, win, 'valid')
        mu12 = filter2(X * Y, win, 'valid')

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = mu11 - mu1_sq
    sigma2_sq = mu22 - mu2_sq
    sigma12 = mu12 - mu1_mu2

    cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
    if nonnegative:
        cs_map = F.relu(cs_map)
    ssim_map = ((2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)) * cs_map
    ssim_val = ssim_map.mean([1, 2, 3])

    if get_weight:
        weights = torch.log((1 + sigma1_sq / C2) * (1 + sigma2_sq / C2))
        return ssim_map, weights

    if get_ssim_map:
        return ssim_map

    if get_cs:
        return ssim_val, cs_map.mean([1, 2, 3])

    return ssim_val


@ARCH_REGISTRY.register()
class SSIM(torch.nn.Module):
    r"""Single-scale structural similarity (SSIM) metric.

    Args:
        - channels: number of channel.
        - downsample: boolean, whether to downsample same as official matlab code.
        - test_y_channel: boolean, whether to use y channel on ycbcr same as official matlab code.
        - color_space: color space used for luminance conversion.
        - crop_border: number of pixels cropped from each image edge.
    """

    def __init__(
        self,
        channels=3,
        downsample=False,
        test_y_channel=True,
        color_space='yiq',
        crop_border=0.0,
    ):
        """Configure SSIM preprocessing and comparison options.

        Args:
            channels (int): Compatibility setting; input channel count is read
                from the input tensor.
            downsample (bool): Enable size-dependent average-pool downsampling.
            test_y_channel (bool): Evaluate the luminance channel for RGB input.
            color_space (str): Color space used for luminance conversion.
            crop_border (int): Number of pixels cropped from each image edge.
        """
        super(SSIM, self).__init__()
        self.downsample = downsample
        self.test_y_channel = test_y_channel
        self.color_space = color_space
        self.crop_border = crop_border
        self.data_range = 255

    def forward(self, X, Y):
        """Compute single-scale SSIM for a pair of image batches.

        Args:
            X (torch.Tensor): Distorted images shaped ``(N, C, H, W)``.
            Y (torch.Tensor): Reference images with the same shape.

        Returns:
            torch.Tensor: Per-image SSIM values.
        """
        assert X.shape == Y.shape, (
            f'Input {X.shape} and reference images should have the same shape'
        )

        if self.crop_border != 0:
            crop_border = self.crop_border
            X = X[..., crop_border:-crop_border, crop_border:-crop_border]
            Y = Y[..., crop_border:-crop_border, crop_border:-crop_border]

        X = preprocess_rgb(
            X, self.test_y_channel, self.data_range, self.color_space
        ).to(torch.float64)
        Y = preprocess_rgb(
            Y, self.test_y_channel, self.data_range, self.color_space
        ).to(torch.float64)

        score = ssim(X, Y, data_range=self.data_range, downsample=self.downsample)
        return score


def ms_ssim(
    X,
    Y,
    win=None,
    data_range=1.0,
    downsample=False,
    test_y_channel=True,
    is_prod=True,
    color_space='yiq',
):
    r"""Compute Multiscale structural similarity for a batch of images.

    Args:
        X: An input tensor. Shape :math:`(N, C, H, W)`.
        Y: A target tensor. Shape :math:`(N, C, H, W)`.
        win: Window setting.
        data_range: Maximum value range of the images.
        downsample: Boolean, whether to downsample which mimics official SSIM matlab code.
        test_y_channel: Boolean, whether to use y channel on ycbcr.
        is_prod: Boolean, calculate product or sum between mcs and weight.
        color_space: Color space used for luminance conversion.

    Returns:
        Index of similarity between two images. Usually in [0, 1] interval.
    """
    if not X.shape == Y.shape:
        raise ValueError('Input images must have the same dimensions.')

    weights = torch.FloatTensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333]).to(X)

    levels = weights.shape[0]
    mcs = []

    # Each pooling step rounds odd dimensions up, independently per axis.
    win_h, win_w = (11, 11) if win is None else win.shape[-2:]
    scale = 2 ** (levels - 1)
    min_h = (win_h - 1) * scale + 1
    min_w = (win_w - 1) * scale + 1
    if X.shape[-2] < min_h or X.shape[-1] < min_w:
        raise ValueError(
            f'Input of size {X.shape[-2]}x{X.shape[-1]} is too small for MS-SSIM '
            f'with {levels} levels and a {win_h}x{win_w} window. '
            f'Expected at least {min_h}x{min_w} pixels (height x width).'
        )

    for _ in range(levels):
        ssim_val, cs = ssim(
            X,
            Y,
            win=win,
            get_cs=True,
            downsample=downsample,
            data_range=data_range,
        )
        mcs.append(cs)
        padding = (X.shape[2] % 2, X.shape[3] % 2)
        X = F.avg_pool2d(X, kernel_size=2, padding=padding)
        Y = F.avg_pool2d(Y, kernel_size=2, padding=padding)

    mcs = torch.stack(mcs, dim=0)

    if is_prod:
        msssim_val = torch.prod((mcs[:-1] ** weights[:-1].unsqueeze(1)), dim=0) * (
            ssim_val ** weights[-1]
        )
    else:
        weights = weights / torch.sum(weights)
        msssim_val = torch.sum((mcs[:-1] * weights[:-1].unsqueeze(1)), dim=0) + (
            ssim_val * weights[-1]
        )

    return msssim_val


@ARCH_REGISTRY.register()
class MS_SSIM(torch.nn.Module):
    r"""Multiscale structural similarity (MS-SSIM) metric.

    References:
        Wang, Zhou, Eero P. Simoncelli, and Alan C. Bovik. "Multiscale structural similarity for image
        quality assessment." In The Thrity-Seventh Asilomar Conference on Signals, Systems & Computers,
        2003, vol. 2, pp. 1398-1402. Ieee, 2003.

    Args:
        channel: Number of channel.
        downsample: Boolean, whether to downsample which mimics official SSIM matlab code.
        test_y_channel: Boolean, whether to use y channel on ycbcr which mimics official matlab code.
    """

    def __init__(
        self,
        channels=3,
        downsample=False,
        test_y_channel=True,
        is_prod=True,
        color_space='yiq',
    ):
        """Configure multiscale SSIM input conversion and aggregation.

        Args:
            channels (int): Compatibility setting; input channels are inferred.
            downsample (bool): Enable the SSIM routine's initial downsampling.
            test_y_channel (bool): Evaluate luminance for RGB images.
            is_prod (bool): Combine scale terms by product rather than the
                implementation's alternative aggregation.
            color_space (str): Color space used for luminance conversion.
        """
        super(MS_SSIM, self).__init__()
        self.downsample = downsample
        self.test_y_channel = test_y_channel
        self.color_space = color_space
        self.is_prod = is_prod
        self.data_range = 255

    def forward(self, X, Y):
        """Compute MS-SSIM for a pair of image batches.

        Args:
            X: An input tensor. Shape :math:`(N, C, H, W)`.
            Y: A target tensor. Shape :math:`(N, C, H, W)`.

        Returns:
            Value of MS-SSIM metric in [0, 1] range.
        """
        assert X.shape == Y.shape, (
            'Input and reference images should have the same shape, '
            f'but got {X.shape} and {Y.shape}'
        )

        X = preprocess_rgb(
            X, self.test_y_channel, self.data_range, self.color_space
        ).to(torch.float64)
        Y = preprocess_rgb(
            Y, self.test_y_channel, self.data_range, self.color_space
        ).to(torch.float64)

        score = ms_ssim(
            X,
            Y,
            data_range=self.data_range,
            downsample=self.downsample,
            is_prod=self.is_prod,
        )
        return score


@ARCH_REGISTRY.register()
class CW_SSIM(torch.nn.Module):
    r"""Complex-Wavelet Structural SIMilarity (CW-SSIM) index.

    References:
        M. P. Sampat, Z. Wang, S. Gupta, A. C. Bovik, M. K. Markey.
        "Complex Wavelet Structural Similarity: A New Image Similarity Index",
        IEEE Transactions on Image Processing, 18(11), 2385-401, 2009.

    Args:
        - channel: Number of channel.
        - test_y_channel: Boolean, whether to use y channel on ycbcr.
        - level: The number of levels to used in the complex steerable pyramid decomposition
        - ori: The number of orientations to be used in the complex steerable pyramid decomposition
        - guardb: How much is discarded from the four image boundaries.
        - K: the constant in the CWSSIM index formula (see the above reference) default value: K=0
    """

    def __init__(
        self,
        channels=1,
        level=4,
        ori=8,
        guardb=0,
        K=0,
        test_y_channel=True,
        color_space='yiq',
    ):
        """Configure the complex-wavelet decomposition and input conversion.

        Args:
            channels (int): Number of channels used to create the averaging
                window.
            level (int): Number of complex steerable-pyramid levels.
            ori (int): Number of orientations in each level.
            guardb (int): Border width discarded in the similarity calculation.
            K (float): Stabilizing constant in the CW-SSIM formula.
            test_y_channel (bool): Convert RGB images to luminance.
            color_space (str): Color space used for luminance conversion.
        """
        super(CW_SSIM, self).__init__()
        self.channels = channels
        self.level = level
        self.ori = ori
        self.guardb = guardb
        self.K = K
        self.test_y_channel = test_y_channel
        self.color_space = color_space
        self.register_buffer('win7', torch.ones(channels, 1, 7, 7) / (7 * 7))

    def conj(self, x, y):
        """Multiply paired real/imaginary coefficients by the conjugate of y.

        Args:
            x (torch.Tensor): Complex values represented in the final
                real/imaginary coordinate.
            y (torch.Tensor): Complex values with a compatible shape.

        Returns:
            torch.Tensor: Complex product, stacked in the second dimension.
        """
        a = x[..., 0]
        b = x[..., 1]
        c = y[..., 0]
        d = -y[..., 1]
        return torch.stack((a * c - b * d, b * c + a * d), dim=1)

    def conv2d_complex(self, x, win, groups=1):
        """Convolve real and imaginary components with the same real filter.

        Args:
            x (torch.Tensor): Complex feature tensor with real/imaginary values
                along dimension 1.
            win (torch.Tensor): Convolution kernel.
            groups (int): Group count forwarded to :func:`torch.nn.functional.conv2d`.

        Returns:
            torch.Tensor: Real and imaginary convolution results stacked in
            the last dimension.
        """
        real = F.conv2d(x[:, 0, ...].unsqueeze(1), win, groups=groups)
        imaginary = F.conv2d(x[:, 1, ...].unsqueeze(1), win, groups=groups)
        return torch.stack((real, imaginary), dim=-1)

    def cw_ssim(self, x, y, test_y_channel):
        r"""Compute CW-SSIM for a batch of images.

        Args:
            x: An input tensor. Shape :math:`(N, C, H, W)`.
            y: A target tensor. Shape :math:`(N, C, H, W)`.
            test_y_channel: Boolean, whether to use y channel on ycbcr.

        Returns:
            Index of similarity between two images. Usually in [0, 1] interval.
        """
        # Whether calculate on y channel of ycbcr
        if test_y_channel and x.shape[1] == 3:
            x = to_y_channel(x, 255, self.color_space)
            y = to_y_channel(y, 255, self.color_space)

        pyr = SCFpyr_PyTorch(
            height=self.level, nbands=self.ori, scale_factor=2, device=x.device
        )
        cw_x = pyr.build(x)
        cw_y = pyr.build(y)

        bandind = self.level
        band_cssim = []

        s = np.array(cw_x[bandind][0].size()[1:3])
        w = fspecial(s - 7 + 1, s[0] / 4, 1).to(x.device)
        gb = int(self.guardb / (2 ** (self.level - 1)))

        self.win7 = self.win7.to(x.dtype)

        for i in range(self.ori):
            band1 = cw_x[bandind][i]
            band2 = cw_y[bandind][i]

            band1 = band1[:, gb : s[0] - gb, gb : s[1] - gb, :]
            band2 = band2[:, gb : s[0] - gb, gb : s[1] - gb, :]

            corr = self.conj(band1, band2)
            corr_band = self.conv2d_complex(corr, self.win7, groups=self.channels)
            varr = (
                (math_util.abs(band1)) ** 2 + (math_util.abs(band2)) ** 2
            ).unsqueeze(1)
            varr_band = F.conv2d(
                varr, self.win7, stride=1, padding=0, groups=self.channels
            )
            cssim_map = (2 * math_util.abs(corr_band) + self.K) / (varr_band + self.K)
            band_cssim.append(
                (cssim_map * w.repeat(cssim_map.shape[0], 1, 1, 1)).sum([2, 3]).mean(1)
            )

        return torch.stack(band_cssim, dim=1).mean(1)

    def forward(self, X, Y):
        r"""Compute CW-SSIM for a pair of image batches.

        Args:
            X: An input tensor. Shape :math:`(N, C, H, W)`.
            Y: A target tensor. Shape :math:`(N, C, H, W)`.

        Returns:
            Value of CW-SSIM metric in [0, 1] range.
        """
        assert X.shape == Y.shape, (
            f'Input {X.shape} and reference images should have the same shape'
        )
        score = self.cw_ssim(
            X.to(torch.float64), Y.to(torch.float64), self.test_y_channel
        )
        return score
