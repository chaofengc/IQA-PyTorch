r"""Debiased Mapping for Full-Reference Image Quality Assessment.

@article{chen2025debiased,
  title={Debiased mapping for full-reference image quality assessment},
  author={Chen, Baoliang and Zhu, Hanwei and Zhu, Lingyu and Wang, Shanshe and Pan, Jingshan and Wang, Shiqi},
  journal={IEEE Transactions on Multimedia},
  year={2025},
  publisher={IEEE}
}

Reference:
    - Arxiv link: https://ieeexplore.ieee.org/abstract/document/10886996
    - Official Github: https://github.com/Baoliang93/DMM
"""

import torch
import torchvision
import torch.nn as nn
from collections import OrderedDict
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from pyiqa.utils.registry import ARCH_REGISTRY

try:
    from torchvision.models import VGG16_Weights
except ImportError:
    VGG16_Weights = None

#----------------------- VGGNet-----------------------------------
names = {'vgg16': ['conv1_1', 'relu1_1', 'conv1_2', 'relu1_2', 'pool1',
                   'conv2_1', 'relu2_1', 'conv2_2', 'relu2_2', 'pool2',
                   'conv3_1', 'relu3_1', 'conv3_2', 'relu3_2',
                   'conv3_3', 'relu3_3', 'pool3',
                   'conv4_1', 'relu4_1', 'conv4_2', 'relu4_2',
                   'conv4_3', 'relu4_3', 'pool4',
                   'conv5_1', 'relu5_1', 'conv5_2', 'relu5_2',
                   'conv5_3', 'relu5_3', 'pool5'],
         }

class FeaturesExtractor(nn.Module):
    """VGG16 feature extractor for DMM.

    Args:
        target_features (tuple[str, ...]): VGG feature names to collect.
        use_input_norm (bool): Whether to apply ImageNet normalization.
        requires_grad (bool): Whether extracted backbone parameters are trainable.
        replace_pooling (bool): Whether to replace max-pooling with L2 pooling.
    """

    def __init__(self, target_features=('relu3_3','relu4_3'),  use_input_norm=False, requires_grad=False, replace_pooling=True):
        """Initialize a VGG16 extractor and select its requested activations.

        Args:
            target_features (tuple[str, ...]): Named VGG activations to return.
            use_input_norm (bool): Normalize inputs using ImageNet channel
                statistics before feature extraction.
            requires_grad (bool): Leave extractor feature parameters trainable.
            replace_pooling (bool): Replace max-pooling layers with L2 pooling.
        """
        super(FeaturesExtractor, self).__init__()
        self.use_input_norm = use_input_norm
        self.target_features = target_features

        if VGG16_Weights is not None:
            model = torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        else:
            model = torchvision.models.vgg16(pretrained=True)
        names_key = 'vgg16'

        if replace_pooling:
            self.model = self.replace_pooling(model)

        if self.use_input_norm:
            mean = torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            self.register_buffer('mean', mean)
            self.register_buffer('std', std)

        self.target_indexes = [names[names_key].index(k) for k in self.target_features]
        self.features = nn.Sequential(*list(model.features.children())[:(max(self.target_indexes) + 1)])

        if not requires_grad:
            for k, v in self.features.named_parameters():
                v.requires_grad = False
            self.features.eval()

    def forward(self, x):
        """Extract configured feature maps from input image tensor."""
        if self.use_input_norm:
            x = (x - self.mean) / self.std

        y = OrderedDict()
        for key, layer in self.features._modules.items():
            x = layer(x)
            if int(key) in self.target_indexes:
                y.update({self.target_features[self.target_indexes.index(int(key))]: x})
        return y

    def _normalize_tensor(sefl, in_feat, eps=1e-10):
        """Normalize each feature vector across channels.

        Args:
            in_feat (torch.Tensor): Feature tensor, normalized along dimension 1.
            eps (float): Stabilizer added to the channel-wise norm.

        Returns:
            torch.Tensor: Feature tensor divided by its channel-wise L2 norm.
        """
        norm_factor = torch.sqrt(torch.sum(in_feat**2, dim=1, keepdim=True))
        return in_feat / (norm_factor + eps)
    
    def replace_pooling(self, module: torch.nn.Module) -> torch.nn.Module:
        """Recursively substitute MaxPool2d layers with L2Pool2d layers.

        Args:
            module (torch.nn.Module): Module tree to process.

        Returns:
            torch.nn.Module: The supplied module tree with pooling replacements.
        """
        module_output = module
        if isinstance(module, torch.nn.MaxPool2d):
            module_output = L2Pool2d(kernel_size=3, stride=2, padding=1)

        for name, child in module.named_children():
            module_output.add_module(name, self.replace_pooling(child))

        return module_output


class L2Pool2d(torch.nn.Module):
    """Apply L2 pooling using a normalized 3x3 Hann window."""

    EPS = 1e-12
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding=1) -> None:
        """Configure the window size, stride, and convolution padding.

        Args:
            kernel_size (int): Side length of the Hann pooling window.
            stride (int): Spatial step between pooling windows.
            padding (int): Zero padding passed to the depthwise convolution.
        """
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.kernel = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply L2 pooling using a Hann filter kernel."""
        if self.kernel is None:
            C = x.size(1)
            self.kernel = self._hann_filter(self.kernel_size).repeat((C, 1, 1, 1)).to(x)

        out = torch.nn.functional.conv2d(
            x ** 2, self.kernel,
            stride=self.stride,
            padding=self.padding,
            groups=x.shape[1]
        )
        return (out + self.EPS).sqrt()

    def _hann_filter(self, kernel_size: int) -> torch.Tensor:
        """Create a normalized 2D Hann kernel.

        Args:
            kernel_size (int): Side length of the square kernel.

        Returns:
            torch.Tensor: Kernel with shape (1, kernel_size, kernel_size).
        """
        window = torch.hann_window(kernel_size + 2, periodic=False)[1:-1]
        kernel = window[:, None] * window[None, :]
        return kernel.view(1, kernel_size, kernel_size) / kernel.sum()


# Singular directions closer than this relative gap share a subspace.
_SVD_RTOL = 1e-4


def _same_singular_group(values):
    tolerance = _SVD_RTOL * values[..., :1]
    gaps = values[..., :-1] - values[..., 1:]
    groups = F.pad(gaps > tolerance, (1, 0)).cumsum(dim=-1)
    return groups.unsqueeze(-1) == groups.unsqueeze(-2)


def _group_average(same_group, dtype):
    members = same_group.to(dtype)
    return members / members.sum(dim=-2, keepdim=True)


def _direction_magnitudes(vectors, values):
    # Within a repeated subspace, the row-wise energy is independent of the
    # solver's choice of basis. For a singleton, this is abs(vectors).
    average = _group_average(_same_singular_group(values.detach()), vectors.dtype)
    energy = vectors.square() @ average
    zero = energy == 0
    return energy.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)


class _PatchSVD(torch.autograd.Function):
    """Differentiate left singular subspaces without dividing by internal gaps."""

    @staticmethod
    def forward(ctx, patches):
        # Use the QR driver on CUDA for accurate small singular values.
        driver = 'gesvd' if patches.is_cuda else None
        left, values, right_h = torch.linalg.svd(
            patches, full_matrices=False, driver=driver
        )
        ctx.save_for_backward(left, values, right_h)
        return left, values

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_left, grad_values):
        left, values, right_h = ctx.saved_tensors
        same_group = _same_singular_group(values)

        # Differentiate the eigenvectors of A @ A.T in the singular basis.
        # Rotations within a group leave its pooled magnitudes unchanged.
        squared = values.square()
        gaps = squared.unsqueeze(-2) - squared.unsqueeze(-1)
        left_grad = (left.mT @ grad_left).masked_fill(same_group, 0)
        left_grad = left_grad / gaps.masked_fill(same_group, 1)
        patch_grad = (left_grad + left_grad.mT) * values.unsqueeze(-2)

        # Use the same slope for a repeated singular value and zero slope
        # in the null space, where the singular-value derivative is ambiguous.
        average = _group_average(same_group, values.dtype)
        value_grad = (average @ grad_values.unsqueeze(-1)).squeeze(-1)
        value_grad = value_grad.masked_fill(values <= _SVD_RTOL * values[..., :1], 0)
        return left @ (patch_grad + torch.diag_embed(value_grad)) @ right_h


def _patch_distance(distorted, reference):
    """Compare patch spectra, weighting by their left singular directions."""
    u_dist, s_dist = _PatchSVD.apply(distorted)
    u_ref, s_ref = _PatchSVD.apply(reference)
    overlap = (
        _direction_magnitudes(u_dist, s_dist) * _direction_magnitudes(u_ref, s_ref)
    ).sum(dim=-1)
    weight = overlap.std(dim=-1) / (overlap.mean(dim=-1) + 1e-9)
    return (s_ref - s_dist).square().sum(dim=-1) * weight


@ARCH_REGISTRY.register()
class DMM(nn.Module):
    """DMM full-reference IQA model.

    Args:
        reduce_dim (int): Reserved compatibility argument.
        kernel_size (int): Reserved compatibility argument.
        features_to_compute (tuple[str, ...]): Feature names used for DMM.
        criterion (torch.nn.Module): Reserved compatibility argument.
        use_dropout (bool): Reserved compatibility argument.
        **kwargs: Reserved compatibility arguments.
    """

    def __init__(self, reduce_dim=256, kernel_size=5, features_to_compute=('relu3_3','relu4_3'), criterion=torch.nn.CosineSimilarity(), use_dropout=True, **kwargs):
        """Initialize DMM's feature extractor and patch comparison settings.

        Args:
            reduce_dim (int): Compatibility argument; not used by this model.
            kernel_size (int): Compatibility argument; patch size is fixed at
                16 in the implementation.
            features_to_compute (tuple[str, ...]): VGG feature names to compare.
            criterion (torch.nn.Module): Similarity criterion retained by the
                model.
            use_dropout (bool): Compatibility argument; no dropout is applied.
            **kwargs: Additional compatibility arguments (currently unused).
        """
        super().__init__()
        self.criterion = criterion
        self.features_extractor = FeaturesExtractor(target_features=features_to_compute, replace_pooling=True)
        self.patchsize = 16
        self.stride = 4
        self.unfold = nn.Unfold(kernel_size=self.patchsize, stride=self.stride )

    def forward(self, Dist, Ref, as_loss=False):
        """Compute DMM score or training loss.

        Args:
            Dist (torch.Tensor): Distorted image tensor ``(N, 3, H, W)``.
            Ref (torch.Tensor): Reference image tensor ``(N, 3, H, W)``.
            as_loss (bool): If ``True``, return mean score for optimization.

        Returns:
            torch.Tensor: Per-sample scores when ``as_loss=False``, otherwise a
            scalar loss tensor.
        """
        distorted_features = self.features_extractor(self.prepare_image_adt(Dist))
        with torch.no_grad():
            reference_features = self.features_extractor(self.prepare_image_adt(Ref))

        score = 0.0
        eps = 1e-6
        for key, distorted in distorted_features.items():
            reference = reference_features[key]
            patch_score = _patch_distance(
                self._extract_patches(distorted), self._extract_patches(reference)
            ).mean(dim=(1, 2))

            x_mean = distorted.mean(dim=(2, 3))
            y_mean = reference.mean(dim=(2, 3))
            similarity = (2 * x_mean * y_mean + eps) / (
                x_mean.square() + y_mean.square() + eps
            )
            score = score + patch_score * torch.exp(-2 * similarity.mean(dim=1))

        if as_loss:
            return score.mean()
        return score

    def _extract_patches(self, features):
        batch, channels = features.shape[:2]
        size = self.patchsize
        # Keep the original DMM patch orientation and group by image/channel.
        patches = self.unfold(features).reshape(batch, channels, size, size, -1)
        return patches.transpose(2, 4).contiguous()

    def prepare_image_adt(self, tensor_image):
        """Adaptively resize large images for stable patch-based scoring."""
        b, c, h, w = tensor_image.shape
        msize = min(w, h)
        if msize > 128:
            tar_size = max(int(msize/(1.0*48))*32, 128)
            tensor_image = F.interpolate(tensor_image, size=tar_size, mode='bilinear',align_corners=False )
        return tensor_image
