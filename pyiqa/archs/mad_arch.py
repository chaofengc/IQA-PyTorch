r"""Most Apparent Distortion (MAD) metric.

Created by: https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/MAD.py

Modified by: Jiadi Mo (https://github.com/JiadiMo)

Note:
    Reference: Larson and Chandler, MAD_index.m and its ical_stat/ical_std MEX routines.
    Pytorch version >= 1.8.0;
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.fft import fftshift
import math

from pyiqa.matlab_utils import math_util
from pyiqa.utils.color_util import to_y_channel
from pyiqa.utils.registry import ARCH_REGISTRY


def extract_patches_2d(
    img: torch.Tensor,
    patch_shape: list = [64, 64],
    step: list = [27, 27],
    batch_first: bool = True,
    keep_last_patch: bool = False,
) -> torch.Tensor:
    """Extract a regular grid of patches from a batched image tensor.

    Images smaller than the requested patch are zero-padded to fit. Float
    ``step`` entries are interpreted as fractions of the corresponding patch
    dimension; integer entries are pixel strides.

    Args:
        img (torch.Tensor): Input tensor of shape ``(B, C, H, W)``.
        patch_shape (list[int]): Patch height and width.
        step (list[int | float]): Vertical and horizontal stride or stride
            fraction.
        batch_first (bool): Return ``(B, P, C, pH, pW)`` when true; otherwise
            return ``(P, B, C, pH, pW)``.
        keep_last_patch (bool): Append patches anchored at the bottom/right
            edges when the regular grid does not reach those edges.

    Returns:
        torch.Tensor: Extracted image patches.
    """
    patch_H, patch_W = patch_shape[0], patch_shape[1]

    if img.size(2) < patch_H:
        num_padded_H_Top = (patch_H - img.size(2)) // 2
        num_padded_H_Bottom = patch_H - img.size(2) - num_padded_H_Top
        padding_H = nn.ConstantPad2d((0, 0, num_padded_H_Top, num_padded_H_Bottom), 0)
        img = padding_H(img)

    if img.size(3) < patch_W:
        num_padded_W_Left = (patch_W - img.size(3)) // 2
        num_padded_W_Right = patch_W - img.size(3) - num_padded_W_Left
        padding_W = nn.ConstantPad2d((num_padded_W_Left, num_padded_W_Right, 0, 0), 0)
        img = padding_W(img)

    step_int = [0, 0]
    step_int[0] = int(patch_H * step[0]) if (isinstance(step[0], float)) else step[0]
    step_int[1] = int(patch_W * step[1]) if (isinstance(step[1], float)) else step[1]
    patches_fold_H = img.unfold(2, patch_H, step_int[0])

    if ((img.size(2) - patch_H) % step_int[0] != 0) and keep_last_patch:
        patches_fold_H = torch.cat(
            (
                patches_fold_H,
                img[
                    :,
                    :,
                    -patch_H:,
                ]
                .permute(0, 1, 3, 2)
                .unsqueeze(2),
            ),
            dim=2,
        )

    patches_fold_HW = patches_fold_H.unfold(3, patch_W, step_int[1])
    if ((img.size(3) - patch_W) % step_int[1] != 0) and keep_last_patch:
        patches_fold_HW = torch.cat(
            (
                patches_fold_HW,
                patches_fold_H[:, :, :, -patch_W:, :]
                .permute(0, 1, 2, 4, 3)
                .unsqueeze(3),
            ),
            dim=3,
        )

    patches = patches_fold_HW.permute(2, 3, 0, 1, 4, 5)
    patches = patches.reshape(-1, img.size(0), img.size(1), patch_H, patch_W)

    if batch_first:
        patches = patches.permute(1, 0, 2, 3, 4)

    return patches


def make_csf(rows, cols, nfreq):
    """Build the contrast-sensitivity frequency weighting array.

    Args:
        rows (int): Number of rows in the frequency grid.
        cols (int): Number of columns in the frequency grid.
        nfreq (float): Frequency scale used to construct the grid.

    Returns:
        numpy.ndarray: 2D contrast-sensitivity weighting array of shape
        ``(rows, cols)``.
    """
    xvals = np.arange(-(cols - 1) / 2.0, (cols + 1) / 2.0)
    yvals = np.arange(-(rows - 1) / 2.0, (rows + 1) / 2.0)

    xplane, yplane = np.meshgrid(xvals, yvals)  # generate mesh
    plane = ((xplane + 1j * yplane) / cols) * 2 * nfreq
    radfreq = np.abs(plane)  # radial frequency

    w = 0.7
    s = (1 - w) / 2 * np.cos(4 * np.angle(plane)) + (1 + w) / 2
    radfreq = radfreq / s

    # Now generate the CSF
    csf = 2.6 * (0.0192 + 0.114 * radfreq) * np.exp(-((0.114 * radfreq) ** 1.1))
    csf[radfreq < 7.8909] = 0.9809

    return csf


def _pad_symmetric(x, pad_top, pad_bottom, pad_left, pad_right):
    """Pad a 4D tensor with edge-repeating symmetric reflection."""
    if pad_left > 0 or pad_right > 0:
        left = x[..., :pad_left].flip(-1) if pad_left > 0 else x[..., :0]
        right = x[..., -pad_right:].flip(-1) if pad_right > 0 else x[..., :0]
        x = torch.cat([left, x, right], dim=-1)
    if pad_top > 0 or pad_bottom > 0:
        top = x[..., :pad_top, :].flip(-2) if pad_top > 0 else x[..., :0, :]
        bottom = x[..., -pad_bottom:, :].flip(-2) if pad_bottom > 0 else x[..., :0, :]
        x = torch.cat([top, x, bottom], dim=-2)
    return x


def get_moments(d, sk=False, bessel=False):
    """Calculate patch means and standard deviations, optionally higher moments.

    Args:
        d (torch.Tensor): Patch tensor with spatial dimensions at indices 3 and
            4, conventionally shaped ``(B, P, C, H, W)``.
        sk (bool): Also compute standardized skewness and kurtosis.
        bessel (bool): Use Bessel's correction (``N - 1``) for standard deviation.

    Returns:
        tuple[torch.Tensor, ...]: ``(mean, std)`` when ``sk`` is false;
        otherwise ``(mean, std, skewness, kurtosis)``. Each result
        retains singleton spatial dimensions.
    """
    # Return the first 4 moments of the data provided
    mean = torch.mean(d, dim=[3, 4], keepdim=True)
    diffs = d - mean
    n = diffs.shape[3] * diffs.shape[4]
    denom = (n - 1) if bessel else n
    var = (
        torch.linalg.vector_norm(diffs, dim=[3, 4], keepdim=True).square()
        / denom
    )
    std = torch.sqrt(var + 1e-12)

    if sk:
        pop_var = torch.linalg.vector_norm(diffs, dim=[3, 4], keepdim=True).square() / n
        nonzero = pop_var > 0
        # Mask before sqrt so backward does not evaluate 0.5 / sqrt(0).
        safe_std = torch.sqrt(torch.where(nonzero, pop_var, torch.ones_like(pop_var)))
        zscores = diffs / safe_std
        squares = zscores * zscores
        kurtoses = torch.where(
            nonzero,
            torch.linalg.vector_norm(squares, dim=[3, 4], keepdim=True).square() / n,
            torch.zeros_like(pop_var),
        )
        skews = torch.where(
            nonzero,
            torch.mean(squares * zscores, dim=[3, 4], keepdim=True),
            torch.zeros_like(pop_var),
        )
        return mean, std, skews, kurtoses
    else:
        return mean, std


def ical_stat(x, p=16, s=4):
    """Compute local standard deviation, skewness, and kurtosis maps.

    Args:
        x (torch.Tensor): Input tensor of shape ``(B, C, H, W)``.
        p (int): Square patch side length.
        s (int): Patch stride.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Standard-deviation,
        skewness, and excess-kurtosis maps reshaped to the patch grid.
    """
    B, C, H, W = x.shape
    rows, cols = (H - (p - s)) // s, (W - (p - s)) // s

    # Every patch is a k x k grid of non-overlapping g x g blocks. Take centred
    # moments of each block once, then merge them per patch with the pairwise
    # (Chan et al.) update, which stays stable on nearly flat patches.
    g = math.gcd(p, s)
    k, t = p // g, s // g
    Hc, Wc = (rows - 1) * s + p, (cols - 1) * s + p
    # Lay each block out as one contiguous row so its sums are plain dot products.
    blocks = (
        x[:, :, :Hc, :Wc].reshape(B, C, Hc // g, g, Wc // g, g).transpose(3, 4).reshape(B, C, Hc // g, Wc // g, g * g)
    )
    block_mean = blocks.mean(dim=-1, keepdim=True)
    d = blocks - block_mean
    d2 = d * d
    block_stats = (block_mean.squeeze(-1), d2.sum(dim=-1), torch.linalg.vecdot(d2, d), torch.linalg.vecdot(d2, d2))

    def merge(stats, dim, n):
        # Merge each run of k overlapping groups of n values along ``dim``.
        mb, s2, s3, s4 = (v.unfold(dim, k, t) for v in stats)
        mean = mb.mean(dim=-1, keepdim=True)
        delta = mb - mean
        delta2 = delta * delta
        return (
            mean.squeeze(-1),
            (s2 + n * delta2).sum(dim=-1),
            (s3 + delta * (3 * s2 + n * delta2)).sum(dim=-1),
            (s4 + delta * (4 * s3 + delta * (6 * s2 + n * delta2))).sum(dim=-1),
        )

    # Merge separably: blocks into g x p row strips, then strips into patches.
    _, m2, m3, m4 = merge(merge(block_stats, 3, g * g), 2, g * g * k)

    n = p * p
    std = torch.sqrt(m2 / (n - 1) + 1e-12)
    nonzero = m2 > 0
    # Mask before sqrt so backward does not evaluate 0.5 / sqrt(0).
    safe_std = torch.sqrt(torch.where(nonzero, m2 / n, torch.ones_like(m2)))
    skews = torch.where(
        nonzero, m3 / n / safe_std**3, torch.zeros_like(m2)
    )
    kurt = torch.where(
        nonzero, m4 / n / safe_std**4, torch.zeros_like(m2)
    )

    return std, skews, kurt


def ical_std(x, p=16, s=4):
    """Compute local means and standard deviations over overlapping patches.

    Args:
        x (torch.Tensor): Input tensor of shape ``(B, C, H, W)``.
        p (int): Square patch side length.
        s (int): Patch stride.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Patch mean and standard-deviation
        maps, each reshaped to ``(B, C, grid_height, grid_width)``.
    """
    B, C, H, W = x.shape
    x1 = extract_patches_2d(x, patch_shape=[p, p], step=[s, s])
    mean, std = get_moments(x1, bessel=True)
    rows, cols = (H - (p - s)) // s, (W - (p - s)) // s
    mean, std = (
        v.flatten(2).transpose(1, 2).reshape(B, C, rows, cols) for v in (mean, std)
    )

    return mean, std


def hi_index(ref_img, dst_img):
    """Compute the high-frequency distortion component of MAD.

    Args:
        ref_img (torch.Tensor): Reference images scaled to the 0--255 domain,
            shaped ``(B, C, H, W)``.
        dst_img (torch.Tensor): Distorted images with the same shape and scale.

    Returns:
        torch.Tensor: Per-channel high-frequency distortion scores, shaped
        ``(B, C)``.
    """
    k = 0.02874
    G = 0.5
    C_slope = 1
    Ci_thrsh = -5
    Cd_thrsh = -5

    ref = k * (ref_img + 1e-12) ** (2.2 / 3)
    dst = k * (torch.abs(dst_img) + 1e-12) ** (2.2 / 3)

    B, C, H, W = ref.shape

    csf = make_csf(H, W, 32)
    csf = (
        torch.from_numpy(csf.reshape(1, 1, H, W, 1))
        .to(ref)
        .expand(1, C, H, W, 2)
    )

    x = torch.fft.fft2(ref)
    x1 = math_util.batch_fftshift2d(x)
    x2 = math_util.batch_ifftshift2d(x1 * csf)
    ref = torch.fft.ifft2(x2).real

    x = torch.fft.fft2(dst)
    x1 = math_util.batch_fftshift2d(x)
    x2 = math_util.batch_ifftshift2d(x1 * csf)
    dst = torch.fft.ifft2(x2).real

    m1_1, _ = ical_std(ref, p=16, s=4)
    B, C, H1, W1 = m1_1.shape

    _, s8 = ical_std(ref, p=8, s=4)
    s8 = s8[:, :, :H1, :W1]
    std_1 = s8.clone()
    # Matches ical_std.c neighborhood minimum over offsets (0, 0), (0, 5), (5, 0), (5, 5)
    # on the 4-pixel block grid.
    for di, dj in ((0, 1), (1, 0), (1, 1)):
        sh = s8[:, :, di:, dj:]
        if sh.shape[-2] > 0 and sh.shape[-1] > 0:
            std_1[:, :, : sh.shape[-2], : sh.shape[-1]] = torch.minimum(
                std_1[:, :, : sh.shape[-2], : sh.shape[-1]], sh
            )
    _, std_2 = ical_std(dst - ref, p=16, s=4)

    BSIZE = 16
    eps = 1e-12

    Ci_ref = torch.log(torch.abs((std_1 + eps) / (m1_1 + eps)))
    Ci_dst = torch.log(torch.abs((std_2 + eps) / (m1_1 + eps)))

    Ci_dst = Ci_dst.masked_fill(m1_1 < G, -1000)

    idx1 = (Ci_ref > Ci_thrsh) & (Ci_dst > (C_slope * (Ci_ref - Ci_thrsh) + Cd_thrsh))
    idx2 = (Ci_ref <= Ci_thrsh) & (Ci_dst > Cd_thrsh)

    msk = Ci_ref.clone()
    msk = msk.masked_fill(~idx1, 0)
    msk = msk.masked_fill(~idx2, 0)
    msk[idx1] = Ci_dst[idx1] - (C_slope * (Ci_ref[idx1] - Ci_thrsh) + Cd_thrsh)
    msk[idx2] = Ci_dst[idx2] - Cd_thrsh

    win = torch.ones((1, 1, BSIZE, BSIZE), dtype=ref.dtype, device=ref.device).repeat(C, 1, 1, 1) / BSIZE**2
    xx = (ref_img - dst_img) ** 2

    # Match MATLAB imfilter(..., 'symmetric', 'same', 'conv') for an even 16x16 kernel.
    xx_pad = _pad_symmetric(xx, 7, 8, 7, 8)
    lmse = F.conv2d(xx_pad, win, stride=1, padding=0, groups=C)

    msk_full = torch.zeros((B, C, H, W), dtype=msk.dtype, device=msk.device)
    msk_full[:, :, : H1 * 4, : W1 * 4] = msk.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
    mp = msk_full * lmse
    if H > 2 * BSIZE + 1 and W > 2 * BSIZE + 1:
        mp = mp[:, :, BSIZE : H - BSIZE - 1, BSIZE : W - BSIZE - 1]
    _, _, mp_h, mp_w = mp.shape
    return torch.norm(mp.reshape(B, C, -1), dim=2) / math.sqrt(mp_h * mp_w) * 200


def gaborconvolve(im):
    """Apply the fixed multiscale, multi-orientation log-Gabor filter bank.

    Args:
        im (torch.Tensor): Image batch shaped ``(B, C, H, W)``.

    Returns:
        list[list[torch.Tensor]]: Complex response tensors indexed first by
        orientation and then by scale; real and imaginary components occupy
        the final dimension.
    """
    nscale = 5  # Number of wavelet scales.
    norient = 4  # Number of filter orientations.
    minWaveLength = 3  # Wavelength of smallest scale filter.
    mult = 3  # Scaling factor between successive filters.
    sigmaOnf = 0.55  # Ratio of the standard deviation of the
    wavelength = [
        minWaveLength,
        minWaveLength * mult,
        minWaveLength * mult**2,
        minWaveLength * mult**3,
        minWaveLength * mult**4,
    ]
    # Ratio of angular interval between filter orientations
    dThetaOnSigma = 1.5

    # Fourier transform of image
    B, C, rows, cols = im.shape
    # imagefft    = torch.rfft(im,2, onesided=False)
    imagefft = torch.fft.fft2(im)
    # Pre-compute to speed up filter construction
    x = np.ones((rows, 1)) * np.arange(-cols / 2.0, (cols / 2.0)) / (cols / 2.0)
    y = np.dot(
        np.expand_dims(np.arange(-rows / 2.0, (rows / 2.0)), 1),
        np.ones((1, cols)) / (rows / 2.0),
    )
    # Matrix values contain *normalised* radius from centre.
    radius = np.sqrt(x**2 + y**2)
    # MATLAB uses round(n/2 + 1) with one-based indexing. After fftshift,
    # this bin must land at DC (0, 0), including for odd dimensions.
    center_r, center_c = (rows + 1) // 2, (cols + 1) // 2
    radius[center_r, center_c] = 1
    radius = np.log(radius)

    # Matrix values contain polar angle.
    theta = np.arctan2(-y, x)
    sintheta = np.sin(theta)
    costheta = np.cos(theta)

    # Calculate the standard deviation
    thetaSigma = math.pi / norient / dThetaOnSigma
    logGabors = []
    for s in range(nscale):
        # Construct the filter - first calculate the radial filter component.
        fo = 1.0 / wavelength[s]  # Centre frequency of filter.
        rfo = fo / 0.5  # Normalised radius from centre of frequency plane
        # corresponding to fo.
        tmp = -(2 * np.log(sigmaOnf) ** 2)
        tmp2 = np.log(rfo)
        logGabors.append(np.exp((radius - tmp2) ** 2 / tmp))
        logGabors[s][center_r, center_c] = 0

    E0 = [[], [], [], []]
    for o in range(norient):
        # Calculate filter angle.
        angl = o * math.pi / norient

        ds = sintheta * np.cos(angl) - costheta * np.sin(angl)  # Difference in sine.
        dc = costheta * np.cos(angl) + sintheta * np.sin(angl)  # Difference in cosine.
        dtheta = np.abs(np.arctan2(ds, dc))  # Absolute angular distance.
        spread = np.exp(
            (-(dtheta**2)) / (2 * thetaSigma**2)
        )  # Calculate the angular filter component.

        for s in range(nscale):
            filter = fftshift(logGabors[s] * spread)
            filter = torch.from_numpy(filter).reshape(1, 1, rows, cols).to(im.device)
            e0 = torch.fft.ifft2(imagefft * filter)
            E0[o].append(torch.stack((e0.real, e0.imag), -1))

    return E0


def lo_index(ref, dst):
    """Compute the local-statistics distortion component of MAD.

    Args:
        ref (torch.Tensor): Reference images shaped ``(B, C, H, W)``.
        dst (torch.Tensor): Distorted images with the same shape.

    Returns:
        torch.Tensor: Per-channel low-frequency distortion scores, shaped
        ``(B, C)``.
    """
    gabRef = gaborconvolve(ref)
    gabDst = gaborconvolve(dst)
    s = [0.5 / 13.25, 0.75 / 13.25, 1 / 13.25, 5 / 13.25, 6 / 13.25]

    mp = 0
    for gb_i in range(4):
        for gb_j in range(5):
            stdref, skwref, krtref = ical_stat(math_util.abs(gabRef[gb_i][gb_j]))
            stddst, skwdst, krtdst = ical_stat(math_util.abs(gabDst[gb_i][gb_j]))
            mp = mp + s[gb_j] * (
                torch.abs(stdref - stddst)
                + 2 * torch.abs(skwref - skwdst)
                + torch.abs(krtref - krtdst)
            )

    BSIZE = 16
    B, C, H, W = ref.shape
    _, _, rows, cols = mp.shape
    mp_full = torch.zeros((B, C, H, W), dtype=mp.dtype, device=mp.device)
    mp_full[:, :, : rows * 4, : cols * 4] = mp.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
    if H > 2 * BSIZE + 1 and W > 2 * BSIZE + 1:
        mp_full = mp_full[:, :, BSIZE : H - BSIZE - 1, BSIZE : W - BSIZE - 1]
    _, _, mp_h, mp_w = mp_full.shape
    return torch.norm(mp_full.reshape(B, C, -1), dim=2) / math.sqrt(mp_h * mp_w)


@ARCH_REGISTRY.register()
class MAD(torch.nn.Module):
    r"""Compute the Most Apparent Distortion (MAD) metric.

    Args:
        channels (int): Number of input channels.
        test_y_channel (bool): Whether to use the Y channel on YCbCr, which mimics
            the official matlab code.

    References:
        Larson, Eric Cooper, and Damon Michael Chandler. "Most apparent distortion: full-reference
        image quality assessment and the role of strategy." Journal of electronic imaging 19, no. 1
        (2010): 011006.
    """

    def __init__(self, channels=3, test_y_channel=False):
        """Configure the image channels and optional luminance conversion.

        Args:
            channels (int): Number of channels expected by the metric.
            test_y_channel (bool): Convert RGB inputs to luminance before
                measuring distortion.
        """
        super(MAD, self).__init__()
        self.channels = channels
        self.test_y_channel = test_y_channel

    def mad(self, ref, dst):
        r"""Compute MAD for a batch of images.

        Args:
            ref: An reference tensor. Shape :math:`(N, C, H, W)`.
            dst: A distortion tensor. Shape :math:`(N, C, H, W)`.
        """
        if self.test_y_channel and ref.shape[1] == 3:
            ref = to_y_channel(ref, 255.0)
            dst = to_y_channel(dst, 255.0)
        else:
            ref = ref * 255
            dst = dst * 255

        # Keep the fractional powers below differentiable at HI == 0 or LO == 0.
        HI = hi_index(ref, dst).clamp_min(1e-8)
        LO = lo_index(ref, dst).clamp_min(1e-8)
        thresh1 = 2.55
        thresh2 = 3.35
        b1 = math.exp(-thresh1 / thresh2)
        b2 = 1 / (math.log(10) * thresh2)
        sig = 1 / (1 + b1 * HI**b2)
        MAD = LO ** (1 - sig) * HI ** (sig)
        return MAD.mean(1)

    def forward(self, X, Y):
        r"""Compute MAD scores for distorted and reference image batches.

        Args:
            X: An input tensor. Shape :math:`(N, C, H, W)`.
            Y: A target tensor. Shape :math:`(N, C, H, W)`.

        Returns:
            MAD score for each image pair in the batch.
        """
        assert X.shape == Y.shape, (
            f'Input and reference images should have the same shape, but got {X.shape} and {Y.shape}'
        )
        score = self.mad(Y, X)
        return score
