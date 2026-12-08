r"""MANIQA proposed by

    MANIQA: Multi-dimension Attention Network for No-Reference Image Quality Assessment
    Sidi Yang, Tianhe Wu, Shuwei Shi, Shanshan Lao, Yuan Gong, Mingdeng Cao, Jiahao Wang and Yujiu Yang.
    CVPR Workshop 2022, winner of NTIRE2022 NRIQA challenge

Reference:
    - Official github: https://github.com/IIGROUP/MANIQA
"""

import torch
import torch.nn as nn
import timm

from timm.models.vision_transformer import Block
from .constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
from .maniqa_swin import SwinTransformer
from einops import rearrange

from pyiqa.utils.registry import ARCH_REGISTRY
from pyiqa.archs.arch_util import load_pretrained_network, random_crop, uniform_crop
from pyiqa.archs.arch_util import get_url_from_name

default_model_urls = {
    'pipal': get_url_from_name('MANIQA_PIPAL-ae6d356b.pth'),
    'koniq': get_url_from_name('ckpt_koniq10k.pt'),
    'kadid': get_url_from_name('ckpt_kadid10k.pt'),
}


class TABlock(nn.Module):
    """Token-attention block used in MANIQA stages."""

    def __init__(self, dim, drop=0.1):
        """Initialize the tablock and configure its layers, parameters, and optional pretrained state.

        Args:
            dim: Embedding or channel width of the attention/feature representation.
            drop: Dropout probability applied by the layer.
        """
        super().__init__()
        self.c_q = nn.Linear(dim, dim)
        self.c_k = nn.Linear(dim, dim)
        self.c_v = nn.Linear(dim, dim)
        self.norm_fact = dim**-0.5
        self.softmax = nn.Softmax(dim=-1)
        self.proj_drop = nn.Dropout(drop)

    def forward(self, x):
        """Apply the token-attention block to the input sequence.

        Args:
            x: Input tensor or activation; image entry points generally use ``(B, C, H, W)`` layout, while internal layers may use other layouts.

        Returns:
            Transformed tensor or feature representation; shape follows the layer configuration.
        """
        _x = x
        B, C, N = x.shape
        q = self.c_q(x)
        k = self.c_k(x)
        v = self.c_v(x)

        attn = q @ k.transpose(-2, -1) * self.norm_fact
        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, C, N)
        x = self.proj_drop(x)
        x = x + _x
        return x


class SaveOutput:
    """Forward-hook collector for intermediate ViT block outputs."""

    def __init__(self):
        """Initialize the save output and configure its layers, parameters, and optional pretrained state.

        """
        self.outputs = []

    def __call__(self, module, module_in, module_out):
        """Handle the save output callback using the supplied inputs.

        Args:
            module: Module whose forward hook was invoked.
            module_in: Tuple of positional inputs received by the hooked module.
            module_out: Output produced by the hooked module.
        """
        self.outputs.append(module_out)

    def clear(self):
        """Clear saved activations and move the hook storage to the requested device.

        """
        self.outputs = []


@ARCH_REGISTRY.register()
class MANIQA(nn.Module):
    """MANIQA no-reference IQA model.

    Evaluation processes crops in batches of five to reduce peak memory usage.

    Args:
        embed_dim (int): Embedding dimension.
        num_outputs (int): Number of output channels.
        patch_size (int): Patch size used by ViT backbone.
        drop (float): Dropout ratio for prediction heads.
        depths (list[int]): Depths of Swin blocks.
        window_size (int): Swin attention window size.
        dim_mlp (int): MLP dimension used in Swin blocks.
        num_heads (list[int]): Number of attention heads in Swin blocks.
        img_size (int): Input crop size.
        num_tab (int): Number of token-attention blocks per stage.
        scale (float): Swin scaling factor.
        test_sample (int): Number of evaluation crops.
        pretrained (bool): Whether to load pretrained model weights.
        pretrained_model_path (str | None): Optional local checkpoint path.
        train_dataset (str): Checkpoint key for pretrained loading.
        default_mean (torch.Tensor | None): Optional custom normalization mean.
        default_std (torch.Tensor | None): Optional custom normalization std.
        **kwargs: Reserved compatibility arguments.
    """

    def __init__(
        self,
        embed_dim=768,
        num_outputs=1,
        patch_size=8,
        drop=0.1,
        depths=[2, 2],
        window_size=4,
        dim_mlp=768,
        num_heads=[4, 4],
        img_size=224,
        num_tab=2,
        scale=0.13,
        test_sample=20,
        pretrained=True,
        pretrained_model_path=None,
        train_dataset='pipal',
        default_mean=None,
        default_std=None,
        **kwargs,
    ):
        """Initialize the maniqa and configure its layers, parameters, and optional pretrained state.

        Args:
            embed_dim: Dimension of the shared image-text or feature embedding.
            num_outputs: Number of items, stages, tokens, or channels configured for this operation.
            patch_size: Spatial size of each non-overlapping image patch or attention window.
            drop: Dropout probability applied by the layer.
            depths: Number of transformer blocks in each stage or branch.
            window_size: Spatial side length of each attention window.
            dim_mlp: Hidden width of the feed-forward MLP.
            num_heads: Number of attention heads.
            img_size: Requested spatial or sequence dimension, compatible with the model configuration.
            num_tab: Number of items, stages, tokens, or channels configured for this operation.
            scale: Scaling factor or embedding scale configured by this model.
            test_sample: Number of test-time image samples or crops used to estimate the score.
            pretrained: Whether to initialize or load pretrained weights.
            pretrained_model_path: Optional local checkpoint path; ``None`` selects the implementation default.
            train_dataset: Training dataset/model variant used to select its weights or preprocessing.
            default_mean: Per-channel input normalization means.
            default_std: Per-channel input normalization standard deviations.
            **kwargs: kwargs value used to configure or compute this operation.
        """
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.input_size = img_size // patch_size
        self.test_sample = test_sample
        self.patches_resolution = (img_size // patch_size, img_size // patch_size)

        self.vit = timm.create_model('vit_base_patch8_224', pretrained=True)
        self.save_output = SaveOutput()
        hook_handles = []
        for layer in self.vit.modules():
            if isinstance(layer, Block):
                handle = layer.register_forward_hook(self.save_output)
                hook_handles.append(handle)

        self.tablock1 = nn.ModuleList()
        for i in range(num_tab):
            tab = TABlock(self.input_size**2)
            self.tablock1.append(tab)

        self.conv1 = nn.Conv2d(embed_dim * 4, embed_dim, 1, 1, 0)
        self.swintransformer1 = SwinTransformer(
            patches_resolution=self.patches_resolution,
            depths=depths,
            num_heads=num_heads,
            embed_dim=embed_dim,
            window_size=window_size,
            dim_mlp=dim_mlp,
            scale=scale,
        )

        self.tablock2 = nn.ModuleList()
        for i in range(num_tab):
            tab = TABlock(self.input_size**2)
            self.tablock2.append(tab)

        self.conv2 = nn.Conv2d(embed_dim, embed_dim // 2, 1, 1, 0)
        self.swintransformer2 = SwinTransformer(
            patches_resolution=self.patches_resolution,
            depths=depths,
            num_heads=num_heads,
            embed_dim=embed_dim // 2,
            window_size=window_size,
            dim_mlp=dim_mlp,
            scale=scale,
        )

        self.fc_score = nn.Sequential(
            nn.Linear(embed_dim // 2, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(embed_dim // 2, num_outputs),
            nn.ReLU(),
        )
        self.fc_weight = nn.Sequential(
            nn.Linear(embed_dim // 2, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(embed_dim // 2, num_outputs),
            nn.Sigmoid(),
        )

        if default_mean is None and default_std is None:
            self.default_mean = torch.Tensor(IMAGENET_INCEPTION_MEAN).view(1, 3, 1, 1)
            self.default_std = torch.Tensor(IMAGENET_INCEPTION_STD).view(1, 3, 1, 1)

        if pretrained_model_path is not None:
            load_pretrained_network(
                self, pretrained_model_path, True, weight_keys='params'
            )
            # load_pretrained_network(self, pretrained_model_path, True, )
        elif pretrained:
            load_pretrained_network(self, default_model_urls[train_dataset], True)

    def extract_feature(self, save_output):
        """Concatenate selected ViT block tokens into MANIQA feature tensor."""
        x6 = save_output.outputs[6][:, 1:]
        x7 = save_output.outputs[7][:, 1:]
        x8 = save_output.outputs[8][:, 1:]
        x9 = save_output.outputs[9][:, 1:]
        x = torch.cat((x6, x7, x8, x9), dim=2)
        return x

    def _forward_patches(self, x):
        _x = self.vit(x)
        x = self.extract_feature(self.save_output)
        self.save_output.outputs.clear()

        # stage 1
        x = rearrange(x, 'b (h w) c -> b c (h w)', h=self.input_size, w=self.input_size)
        for tab in self.tablock1:
            x = tab(x)
        x = rearrange(x, 'b c (h w) -> b c h w', h=self.input_size, w=self.input_size)
        x = self.conv1(x)
        x = self.swintransformer1(x)

        # stage2
        x = rearrange(x, 'b c h w -> b c (h w)', h=self.input_size, w=self.input_size)
        for tab in self.tablock2:
            x = tab(x)
        x = rearrange(x, 'b c (h w) -> b c h w', h=self.input_size, w=self.input_size)
        x = self.conv2(x)
        x = self.swintransformer2(x)

        x = rearrange(x, 'b c h w -> b (h w) c', h=self.input_size, w=self.input_size)

        return self.fc_score(x), self.fc_weight(x)

    def forward(self, x):
        """Predict image quality score.

        Args:
            x (torch.Tensor): Input tensor with shape ``(N, 3, H, W)``.

        Returns:
            torch.Tensor: Predicted score tensor with shape ``(N, 1)``.
        """
        x = (x - self.default_mean.to(x)) / self.default_std.to(x)
        bsz = x.shape[0]

        if self.training:
            x = random_crop(x, crop_size=224, crop_num=1)
            per_patch_score, per_patch_weight = self._forward_patches(x)
        else:
            x = uniform_crop(x, crop_size=224, crop_num=self.test_sample)
            outputs = [self._forward_patches(chunk) for chunk in x.split(5)]
            per_patch_score = torch.cat([output[0] for output in outputs], dim=0)
            per_patch_weight = torch.cat([output[1] for output in outputs], dim=0)

        per_patch_score = per_patch_score.reshape(bsz, -1)
        per_patch_weight = per_patch_weight.reshape(bsz, -1)

        score = (per_patch_weight * per_patch_score).sum(dim=-1) / (
            per_patch_weight.sum(dim=-1) + 1e-8
        )
        return score.unsqueeze(1)
