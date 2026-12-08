"""TOP-IQ metric, proposed by

TOPIQ: A Top-down Approach from Semantics to Distortions for Image Quality Assessment.
Chaofeng Chen, Jiadi Mo, Jingwen Hou, Haoning Wu, Liang Liao, Wenxiu Sun, Qiong Yan, Weisi Lin.
Transactions on Image Processing, 2024.

Paper link: https://arxiv.org/abs/2308.03060

"""

import torch
from torch import nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

import timm
from .constants import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    OPENAI_CLIP_MEAN,
    OPENAI_CLIP_STD,
)
from pyiqa.utils.registry import ARCH_REGISTRY
from pyiqa.utils.download_util import DEFAULT_CACHE_DIR
from pyiqa.archs.arch_util import dist_to_mos, load_pretrained_network, uniform_crop

import copy
from .clip_model import load
from .topiq_swin import create_swin

from facexlib.utils.face_restoration_helper import FaceRestoreHelper
import warnings
from pyiqa.archs.arch_util import get_url_from_name


default_model_urls = {
    'cfanet_fr_kadid_res50': get_url_from_name('cfanet_fr_kadid_res50-2c4cc61d.pth'),
    'cfanet_fr_pipal_res50': get_url_from_name('cfanet_fr_pipal_res50-69bbe5ba.pth'),
    'cfanet_nr_flive_res50': get_url_from_name('cfanet_nr_flive_res50-ded1c74e.pth'),
    'cfanet_nr_koniq_res50': get_url_from_name('cfanet_nr_koniq_res50-9a73138b.pth'),
    'cfanet_nr_spaq_res50': get_url_from_name('cfanet_nr_spaq_res50-a7f799ac.pth'),
    'cfanet_iaa_ava_res50': get_url_from_name('cfanet_iaa_ava_res50-3cd62bb3.pth'),
    'cfanet_iaa_ava_swin': get_url_from_name('cfanet_iaa_ava_swin-393b41b4.pth'),
    'topiq_nr_gfiqa_res50': get_url_from_name('topiq_nr_gfiqa_res50-d76bf1ae.pth'),
    'topiq_nr_cgfiqa_res50': get_url_from_name('topiq_nr_cgfiqa_res50-0a8b8e4f.pth'),
    'topiq_nr_cgfiqa_swin': get_url_from_name('topiq_nr_gfiqa_swin-7bb80a60.pth'),
}


def _get_clones(module, N):
    """Return ``N`` deep-copied modules in a :class:`~torch.nn.ModuleList`."""
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Resolve activation callable from string name.

    Args:
        activation (str): Activation name. Supported values are ``'relu'``,
            ``'gelu'``, and ``'glu'``.

    Returns:
        Callable: Activation function from :mod:`torch.nn.functional`.

    Raises:
        RuntimeError: If ``activation`` is unsupported.
    """
    if activation == 'relu':
        return F.relu
    if activation == 'gelu':
        return F.gelu
    if activation == 'glu':
        return F.glu
    raise RuntimeError(f'activation should be relu/gelu, not {activation}.')


class TransformerEncoderLayer(nn.Module):
    """Transformer encoder layer used in local self-attention blocks."""
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation='gelu',
        normalize_before=False,
    ):
        """Initialize the transformer encoder layer and configure its layers, parameters, and optional pretrained state.

        Args:
            d_model: Transformer embedding width.
            nhead: Number of attention heads.
            dim_feedforward: Hidden width of the transformer feed-forward network.
            dropout: Dropout probability used by the projection or transformer layers.
            activation: Activation-layer constructor or activation mode.
            normalize_before: Whether to apply layer normalization before the attention/feed-forward operations.
        """
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def forward(self, src):
        """Apply the transformer encoder layer computation to the provided activations.

        Args:
            src: Source sequence or feature tensor supplied to the transformer encoder.

        Returns:
            Transformed tensor or feature representation; shape follows the layer configuration.
        """
        src2 = self.norm1(src)
        q = k = src2
        src2 = self.self_attn(q, k, value=src2, need_weights=False)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src


class TransformerDecoderLayer(nn.Module):
    """Transformer decoder layer used for cross-scale attention."""
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation='gelu',
        normalize_before=False,
    ):
        """Initialize the transformer decoder layer and configure its layers, parameters, and optional pretrained state.

        Args:
            d_model: Transformer embedding width.
            nhead: Number of attention heads.
            dim_feedforward: Hidden width of the transformer feed-forward network.
            dropout: Dropout probability used by the projection or transformer layers.
            activation: Activation-layer constructor or activation mode.
            normalize_before: Whether to apply layer normalization before the attention/feed-forward operations.
        """
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def forward(self, tgt, memory):
        """Apply the transformer decoder layer computation to the provided activations.

        Args:
            tgt: Target/decoder sequence tensor.
            memory: Encoder output sequence attended to by the decoder.

        Returns:
            Transformed tensor or feature representation; shape follows the layer configuration.
        """
        memory = self.norm2(memory)
        tgt2 = self.norm1(tgt)
        tgt2 = self.multihead_attn(
            query=tgt2, key=memory, value=memory, need_weights=False
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt


class TransformerEncoder(nn.Module):
    """Stacked wrapper for encoder layers."""
    def __init__(self, encoder_layer, num_layers):
        """Initialize the transformer encoder and configure its layers, parameters, and optional pretrained state.

        Args:
            encoder_layer: Encoder-layer instance to clone for the transformer stack.
            num_layers: Number of items, stages, tokens, or channels configured for this operation.
        """
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, src):
        """Apply the transformer encoder computation to the provided activations.

        Args:
            src: Source sequence or feature tensor supplied to the transformer encoder.

        Returns:
            Transformed tensor or feature representation; shape follows the layer configuration.
        """
        output = src

        for layer in self.layers:
            output = layer(output)

        return output


class TransformerDecoder(nn.Module):
    """Stacked wrapper for decoder layers."""
    def __init__(self, decoder_layer, num_layers):
        """Initialize the transformer decoder and configure its layers, parameters, and optional pretrained state.

        Args:
            decoder_layer: Decoder-layer instance to clone for the transformer stack.
            num_layers: Number of items, stages, tokens, or channels configured for this operation.
        """
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, tgt, memory):
        """Apply the transformer decoder computation to the provided activations.

        Args:
            tgt: Target/decoder sequence tensor.
            memory: Encoder output sequence attended to by the decoder.

        Returns:
            Transformed tensor or feature representation; shape follows the layer configuration.
        """
        output = tgt

        for layer in self.layers:
            output = layer(output, memory)

        return output


class GatedConv(nn.Module):
    """Gated local pooling module for no-reference feature aggregation."""
    def __init__(self, weightdim, ksz=3):
        """Initialize the gated conv and configure its layers, parameters, and optional pretrained state.

        Args:
            weightdim: Number of learned gating weights or channels.
            ksz: Spatial kernel size of the gated convolution.
        """
        super().__init__()

        self.splitconv = nn.Conv2d(weightdim, weightdim * 2, 1, 1, 0)
        self.act = nn.GELU()

        self.weight_blk = nn.Sequential(
            nn.Conv2d(weightdim, 64, 1, stride=1),
            nn.GELU(),
            nn.Conv2d(64, 64, ksz, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, ksz, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """Compute the TOPIQ prediction for the supplied image or image pair.

        Args:
            x: Input tensor or activation; image entry points generally use ``(B, C, H, W)`` layout, while internal layers may use other layouts.

        Returns:
            Quality score tensor, generally one score per input image or image pair.
        """
        x1, x2 = self.splitconv(x).chunk(2, dim=1)
        weight = self.weight_blk(x2)
        x1 = self.act(x1)
        return x1 * weight


@ARCH_REGISTRY.register()
class CFANet(nn.Module):
    """TOPIQ/CFANet architecture for NR and FR quality prediction.

    Args:
        semantic_model_name (str): Backbone name, for example ``'resnet50'``,
            ``'clip_ViT-B/32'``, or a Swin variant.
        model_name (str): Registered checkpoint key.
        backbone_pretrain (bool): Whether to load pretrained backbone weights.
        in_size (tuple[int, int] | None): Optional training input size.
        use_ref (bool): Whether to use a reference image input.
        num_class (int): Number of output dimensions.
        num_crop (int): Number of evaluation crops.
        crop_size (int): Crop size for multi-crop evaluation.
        inter_dim (int): Intermediate feature dimension.
        num_heads (int): Attention head count.
        num_attn_layers (int): Number of attention layers per block.
        dprate (float): Dropout probability.
        activation (str): Activation name.
        pretrained (bool): Whether to load pretrained CFANet checkpoint.
        pretrained_model_path (str | None): Optional local checkpoint path.
        out_act (bool): Whether to apply positive output activation for scalar
            prediction.
        block_pool (str): Feature block pooling mode.
        test_img_size (tuple[int, int] | None): Optional test-time resize.
        align_crop_face (bool): Whether to run face alignment for GFIQA models.
        default_mean (tuple[float, float, float]): Input normalization mean.
        default_std (tuple[float, float, float]): Input normalization std.

    Notes:
        Set ``use_ref=True`` for full-reference mode and ``use_ref=False`` for
        no-reference mode.
    """
    def __init__(
        self,
        semantic_model_name='resnet50',
        model_name='cfanet_nr_koniq_res50',
        backbone_pretrain=True,
        in_size=None,
        use_ref=True,
        num_class=1,
        num_crop=1,
        crop_size=256,
        inter_dim=256,
        num_heads=4,
        num_attn_layers=1,
        dprate=0.1,
        activation='gelu',
        pretrained=True,
        pretrained_model_path=None,
        out_act=False,
        block_pool='weighted_avg',
        test_img_size=None,
        align_crop_face=True,
        default_mean=IMAGENET_DEFAULT_MEAN,
        default_std=IMAGENET_DEFAULT_STD,
    ):
        """Initialize the cfanet and configure its layers, parameters, and optional pretrained state.

        Args:
            semantic_model_name: Identifier of the semantic feature model used for image/text guidance.
            model_name: Registered backbone or model identifier.
            backbone_pretrain: Whether to initialize the visual backbone from pretrained weights.
            in_size: Requested spatial or sequence dimension, compatible with the model configuration.
            use_ref: Whether to use reference-image features in the model.
            num_class: Number of items, stages, tokens, or channels configured for this operation.
            num_crop: Number of image crops used for inference or training.
            crop_size: Spatial size of each crop.
            inter_dim: Intermediate embedding dimension used by cross-attention.
            num_heads: Number of attention heads.
            num_attn_layers: Number of items, stages, tokens, or channels configured for this operation.
            dprate: Drop-path probability used by the attention blocks.
            activation: Activation-layer constructor or activation mode.
            pretrained: Whether to initialize or load pretrained weights.
            pretrained_model_path: Optional local checkpoint path; ``None`` selects the implementation default.
            out_act: Output activation applied to the predicted quality value.
            block_pool: Pooling configuration for transformer or feature blocks.
            test_img_size: Requested spatial or sequence dimension, compatible with the model configuration.
            align_crop_face: Whether to align/crop face regions during preprocessing.
            default_mean: Per-channel input normalization means.
            default_std: Per-channel input normalization standard deviations.
        """
        super().__init__()

        self.in_size = in_size

        self.model_name = model_name
        self.semantic_model_name = semantic_model_name
        self.semantic_level = -1
        self.crop_size = crop_size
        self.use_ref = use_ref

        self.num_class = num_class
        self.block_pool = block_pool
        self.test_img_size = test_img_size

        self.align_crop_face = align_crop_face

        # =============================================================
        # define semantic backbone network
        # =============================================================

        if 'swin' in semantic_model_name:
            self.semantic_model = create_swin(
                semantic_model_name, pretrained=True, drop_path_rate=0.0
            )
            feature_dim = self.semantic_model.num_features
            feature_dim_list = [
                int(self.semantic_model.embed_dim * 2**i)
                for i in range(self.semantic_model.num_layers)
            ]
            feature_dim_list = feature_dim_list[1:] + [feature_dim]
            all_feature_dim = sum(feature_dim_list)
        elif 'clip' in semantic_model_name:
            semantic_model_name = semantic_model_name.replace('clip_', '')
            self.semantic_model = [load(semantic_model_name, 'cpu')]
            feature_dim_list = self.semantic_model[0].visual.feature_dim_list
            default_mean, default_std = OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
        else:
            self.semantic_model = timm.create_model(
                semantic_model_name, pretrained=backbone_pretrain, features_only=True
            )
            feature_dim_list = self.semantic_model.feature_info.channels()
            feature_dim = feature_dim_list[self.semantic_level]
            all_feature_dim = sum(feature_dim_list)
            self.fix_bn(self.semantic_model)

        self.default_mean = torch.Tensor(default_mean).view(1, 3, 1, 1)
        self.default_std = torch.Tensor(default_std).view(1, 3, 1, 1)

        # =============================================================
        # define self-attention and cross scale attention blocks
        # =============================================================

        self.fusion_mul = 3 if use_ref else 1
        ca_layers = sa_layers = num_attn_layers

        self.act_layer = nn.GELU() if activation == 'gelu' else nn.ReLU()
        dim_feedforward = min(4 * inter_dim, 2048)

        # gated local pooling and self-attention
        tmp_layer = TransformerEncoderLayer(
            inter_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            normalize_before=True,
            dropout=dprate,
            activation=activation,
        )
        self.sa_attn_blks = nn.ModuleList()
        self.dim_reduce = nn.ModuleList()
        self.weight_pool = nn.ModuleList()
        for idx, dim in enumerate(feature_dim_list):
            dim = dim * 3 if use_ref else dim
            if use_ref:
                self.weight_pool.append(
                    nn.Sequential(
                        nn.Conv2d(dim // 3, 64, 1, stride=1),
                        self.act_layer,
                        nn.Conv2d(64, 64, 3, stride=1, padding=1),
                        self.act_layer,
                        nn.Conv2d(64, 1, 3, stride=1, padding=1),
                        nn.Sigmoid(),
                    )
                )
            else:
                self.weight_pool.append(GatedConv(dim))

            self.dim_reduce.append(
                nn.Sequential(
                    nn.Conv2d(dim, inter_dim, 1, 1),
                    self.act_layer,
                )
            )

            self.sa_attn_blks.append(TransformerEncoder(tmp_layer, sa_layers))

        # cross scale attention
        self.attn_blks = nn.ModuleList()
        tmp_layer = TransformerDecoderLayer(
            inter_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            normalize_before=True,
            dropout=dprate,
            activation=activation,
        )
        for i in range(len(feature_dim_list) - 1):
            self.attn_blks.append(TransformerDecoder(tmp_layer, ca_layers))

        # attention pooling and MLP layers
        self.attn_pool = TransformerEncoderLayer(
            inter_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            normalize_before=True,
            dropout=dprate,
            activation=activation,
        )

        linear_dim = inter_dim
        self.score_linear = [
            nn.LayerNorm(linear_dim),
            nn.Linear(linear_dim, linear_dim),
            self.act_layer,
            nn.LayerNorm(linear_dim),
            nn.Linear(linear_dim, linear_dim),
            self.act_layer,
            nn.Linear(linear_dim, self.num_class),
        ]

        # make sure output is positive, useful for 2AFC datasets with probability labels
        if out_act and self.num_class == 1:
            self.score_linear.append(nn.Softplus())

        if self.num_class > 1:
            self.score_linear.append(nn.Softmax(dim=-1))

        self.score_linear = nn.Sequential(*self.score_linear)

        self.h_emb = nn.Parameter(torch.randn(1, inter_dim // 2, 32, 1))
        self.w_emb = nn.Parameter(torch.randn(1, inter_dim // 2, 1, 32))

        nn.init.trunc_normal_(self.h_emb.data, std=0.02)
        nn.init.trunc_normal_(self.w_emb.data, std=0.02)
        self._init_linear(self.dim_reduce)
        self._init_linear(self.sa_attn_blks)
        self._init_linear(self.attn_blks)
        self._init_linear(self.attn_pool)

        if pretrained_model_path is not None:
            load_pretrained_network(
                self, pretrained_model_path, False, weight_keys='params'
            )
        elif pretrained:
            load_pretrained_network(
                self, default_model_urls[model_name], True, weight_keys='params'
            )

        self.eps = 1e-8
        self.crops = num_crop

        if 'gfiqa' in model_name:
            # facexlib still initializes RetinaFace via deprecated torchvision
            # arguments on some versions; suppress only those known warnings.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    'ignore',
                    message="The parameter 'pretrained' is deprecated since 0\\.13 and may be removed in the future, please use 'weights' instead\\.",
                    category=UserWarning,
                )
                warnings.filterwarnings(
                    'ignore',
                    message="Arguments other than a weight enum or `None` for 'weights' are deprecated since 0\\.13 and may be removed in the future\\.",
                    category=UserWarning,
                )
                self.face_helper = FaceRestoreHelper(
                    1,
                    face_size=512,
                    crop_ratio=(1, 1),
                    det_model='retinaface_resnet50',
                    save_ext='png',
                    use_parse=True,
                    model_rootpath=DEFAULT_CACHE_DIR,
                )

    def _init_linear(self, m):
        """Perform the internal init linear operation used by cfanet.

        Args:
            m: Module whose parameters or initialization are being handled.
        """
        for module in m.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight.data)
                nn.init.constant_(module.bias.data, 0)

    def preprocess(self, x):
        """Perform the preprocess operation for cfanet.

        Args:
            x: Input tensor or activation; image entry points generally use ``(B, C, H, W)`` layout, while internal layers may use other layouts.

        Returns:
            Computed result; type and shape follow the supplied inputs and model configuration.
        """
        x = (x - self.default_mean.to(x)) / self.default_std.to(x)
        return x

    def fix_bn(self, model):
        """Perform the fix bn operation for cfanet.

        Args:
            model: Model instance whose parameters or attributes are used by this helper.
        """
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                for p in m.parameters():
                    p.requires_grad = False
                m.eval()

    def get_swin_feature(self, model, x):
        """Return the swin feature value derived from the supplied configuration or input.

        Args:
            model: Model instance whose parameters or attributes are used by this helper.
            x: Input tensor or activation; image entry points generally use ``(B, C, H, W)`` layout, while internal layers may use other layouts.

        Returns:
            Computed result; type and shape follow the supplied inputs and model configuration.
        """
        b, c, h, w = x.shape
        x = model.patch_embed(x)
        if model.absolute_pos_embed is not None:
            x = x + model.absolute_pos_embed
        x = model.pos_drop(x)
        feat_list = []
        for ly in model.layers:
            x = ly(x)
            feat_list.append(x)

        h, w = h // 8, w // 8
        for idx, f in enumerate(feat_list):
            feat_list[idx] = f.transpose(1, 2).reshape(b, f.shape[-1], h, w)
            if idx < len(feat_list) - 2:
                h, w = h // 2, w // 2

        return feat_list

    def dist_func(self, x, y, eps=1e-12):
        """Perform the dist func operation for cfanet.

        Args:
            x: Input tensor or activation; image entry points generally use ``(B, C, H, W)`` layout, while internal layers may use other layouts.
            y: Reference-image tensor or target quality value, depending on whether the metric is full-reference or regression-based.
            eps: Small positive constant used to avoid division by zero.

        Returns:
            Computed result; type and shape follow the supplied inputs and model configuration.
        """
        return torch.sqrt((x - y) ** 2 + eps)

    def forward_cross_attention(self, x, y=None):
        # resize image when testing
        """Compute cross-attention between the distorted and reference feature sequences.

        Args:
            x: Input tensor or activation; image entry points generally use ``(B, C, H, W)`` layout, while internal layers may use other layouts.
            y: Reference-image tensor or target quality value, depending on whether the metric is full-reference or regression-based.

        Returns:
            Computed result; type and shape follow the supplied inputs and model configuration.
        """
        if not self.training:
            if 'swin' in self.semantic_model_name:
                x = TF.resize(
                    x, [384, 384], antialias=True
                )  # swin require square inputs
            elif self.test_img_size is not None:
                x = TF.resize(x, self.test_img_size, antialias=True)

        x = self.preprocess(x)
        if self.use_ref:
            y = self.preprocess(y)

        if 'swin' in self.semantic_model_name:
            dist_feat_list = self.get_swin_feature(self.semantic_model, x)
            if self.use_ref:
                ref_feat_list = self.get_swin_feature(self.semantic_model, y)
            self.semantic_model.eval()
        elif 'clip' in self.semantic_model_name:
            visual_model = self.semantic_model[0].visual.to(x.device)
            dist_feat_list = visual_model.forward_features(x)
            if self.use_ref:
                ref_feat_list = visual_model.forward_features(y)
        else:
            dist_feat_list = self.semantic_model(x)
            if self.use_ref:
                ref_feat_list = self.semantic_model(y)
            self.fix_bn(self.semantic_model)
            self.semantic_model.eval()

        # Consume feature lists from coarse to fine so processed maps can be freed.
        dist_feat_list = list(dist_feat_list)
        if self.use_ref:
            ref_feat_list = list(ref_feat_list)

        start_level = 0
        end_level = len(dist_feat_list)

        b, c, th, tw = dist_feat_list[end_level - 1].shape
        pos_emb = torch.cat(
            (
                self.h_emb.repeat(1, 1, 1, self.w_emb.shape[3]),
                self.w_emb.repeat(1, 1, self.h_emb.shape[2], 1),
            ),
            dim=1,
        )

        token_feat_list = []
        for i in reversed(range(start_level, end_level)):
            tmp_dist_feat = dist_feat_list.pop()

            # gated local pooling
            if self.use_ref:
                tmp_ref_feat = ref_feat_list.pop()
                diff = self.dist_func(tmp_dist_feat, tmp_ref_feat)

                tmp_feat = torch.cat([tmp_dist_feat, tmp_ref_feat, diff], dim=1)
                weight = self.weight_pool[i](diff)
                tmp_feat = tmp_feat * weight
            else:
                tmp_feat = self.weight_pool[i](tmp_dist_feat)

            if tmp_feat.shape[2] > th and tmp_feat.shape[3] > tw:
                tmp_feat = F.adaptive_avg_pool2d(tmp_feat, (th, tw))

            # self attention
            tmp_pos_emb = F.interpolate(
                pos_emb, size=tmp_feat.shape[2:], mode='bicubic', align_corners=False
            )
            tmp_pos_emb = tmp_pos_emb.flatten(2).permute(2, 0, 1)

            tmp_feat = self.dim_reduce[i](tmp_feat)
            tmp_feat = tmp_feat.flatten(2).permute(2, 0, 1)
            tmp_feat = tmp_feat + tmp_pos_emb

            tmp_feat = self.sa_attn_blks[i](tmp_feat)
            token_feat_list.append(tmp_feat)

        # high level -> low level: coarse to fine
        query = token_feat_list[0]
        query_list = [query]
        for i in range(len(token_feat_list) - 1):
            key_value = token_feat_list[i + 1]
            query = self.attn_blks[i](query, key_value)
            query_list.append(query)

        final_feat = self.attn_pool(query)
        out_score = self.score_linear(final_feat.mean(dim=0))

        return out_score

    def preprocess_face(self, x):
        """Perform the preprocess face operation for cfanet.

        Args:
            x: Input tensor or activation; image entry points generally use ``(B, C, H, W)`` layout, while internal layers may use other layouts.

        Returns:
            Computed result; type and shape follow the supplied inputs and model configuration.
        """
        warnings.warn(
            'The faces will be aligned, cropped and resized to 512x512 with facexlib. Currently, this metric does not support batch size > 1 and gradient backpropagation.',
            UserWarning,
        )
        # warning message
        device = x.device
        assert x.shape[0] == 1, f'Only support batch size 1, but got {x.shape[0]}'
        self.face_helper.clean_all()
        self.face_helper.input_img = x[0].permute(1, 2, 0).cpu().numpy() * 255
        self.face_helper.input_img = self.face_helper.input_img[..., ::-1]
        if (
            self.face_helper.get_face_landmarks_5(
                only_center_face=True, eye_dist_threshold=5
            )
            > 0
        ):
            self.face_helper.align_warp_face()
            x = self.face_helper.cropped_faces[0]
            x = (
                torch.from_numpy(x[..., ::-1].copy())
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
                / 255.0
            )
            return x.to(device)
        else:
            assert False, 'No face detected in the input image.'

    def forward(self, x, y=None, return_mos=True, return_dist=False):
        """Compute quality prediction.

        Args:
            x (torch.Tensor): Distorted image tensor with shape ``(N, 3, H, W)``.
            y (torch.Tensor | None): Optional reference image tensor with shape
                ``(N, 3, H, W)``. Required when ``use_ref`` is ``True``.
            return_mos (bool): Whether to return mapped MOS output.
            return_dist (bool): Whether to return raw distance/logit output.

        Returns:
            torch.Tensor | list[torch.Tensor]: Single tensor when one output is
            requested, otherwise ``[mos, dist]`` in that order.

        Raises:
            AssertionError: If ``use_ref`` is ``True`` but ``y`` is not given.
        """
        if self.use_ref:
            assert y is not None, 'Please input y when use reference is True.'
        else:
            y = None

        if 'gfiqa' in self.model_name:
            if self.align_crop_face:
                x = self.preprocess_face(x)

        if self.crops > 1 and not self.training:
            bsz = x.shape[0]
            if y is not None:
                x, y = uniform_crop([x, y], self.crop_size, self.crops)
            else:
                x = uniform_crop([x], self.crop_size, self.crops)[0]

            score = self.forward_cross_attention(x, y)
            score = score.reshape(bsz, self.crops, self.num_class)
            score = score.mean(dim=1)
        else:
            score = self.forward_cross_attention(x, y)

        mos = dist_to_mos(score)

        return_list = []
        if return_mos:
            return_list.append(mos)
        if return_dist:
            return_list.append(score)

        if len(return_list) > 1:
            return return_list
        else:
            return return_list[0]
