"""LIQE model.

github repo link: https://github.com/zwx8981/LIQE

Cite as:
@inproceedings{zhang2023liqe,
  title={Blind Image Quality Assessment via Vision-Language Correspondence: A Multitask Learning Perspective},
  author={Zhang, Weixia and Zhai, Guangtao and Wei, Ying and Yang, Xiaokang and Ma, Kede},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={14071--14081},
  year={2023}
}

"""

import torch
import torch.nn as nn
import os

from .constants import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD

from pyiqa.utils.registry import ARCH_REGISTRY
from pyiqa.utils.download_util import DEFAULT_CACHE_DIR
from pyiqa.archs.arch_util import load_pretrained_network

from .clip_imports import clip
from .clip_model import load
import torch.nn.functional as F
from itertools import product
from pyiqa.archs.arch_util import get_url_from_name

qualitys = ['bad', 'poor', 'fair', 'good', 'perfect']
scenes = [
    'animal',
    'cityscape',
    'human',
    'indoor',
    'landscape',
    'night',
    'plant',
    'still_life',
    'others',
]
dists_map = [
    'jpeg2000 compression',
    'jpeg compression',
    'noise',
    'blur',
    'color',
    'contrast',
    'overexposure',
    'underexposure',
    'spatial',
    'quantization',
    'other',
]

default_model_urls = {
    'koniq': get_url_from_name('liqe_koniq.pt'),
    'mix': get_url_from_name('liqe_mix.pt'),
}


@ARCH_REGISTRY.register()
class LIQE(nn.Module):
    """LIQE no-reference quality predictor based on CLIP text-image matching.

    Args:
        model_type (str): Output type name for compatibility.
        backbone (str): CLIP backbone. Only ``'ViT-B/32'`` is supported.
        step (int): Sliding stride for 224x224 patch extraction.
        num_patch (int): Number of selected patches per image.
        pretrained (bool | str): Whether to load pretrained weights. When set to
            ``'mix'``, the multitask checkpoint is used.
        pretrained_model_path (str | None): Optional local checkpoint path.
        mtl (bool): Whether to enable multitask (quality/scene/distortion) text
            prompts.
    """

    def __init__(
        self,
        model_type='liqe',
        backbone='ViT-B/32',
        step=32,
        num_patch=15,
        pretrained=True,
        pretrained_model_path=None,
        mtl=False,
    ) -> None:
        """Initialize the liqe and configure its layers, parameters, and optional pretrained state.

        Args:
            model_type: Registered model variant or task configuration.
            backbone: Feature-extractor backbone identifier or module.
            step: Sampling interval or step size for patch/crop extraction.
            num_patch: Number of sampled patches used to form the image representation.
            pretrained: Whether to initialize or load pretrained weights.
            pretrained_model_path: Optional local checkpoint path; ``None`` selects the implementation default.
            mtl: Whether to use the multi-task learning configuration.
        """
        super().__init__()
        assert backbone == 'ViT-B/32', 'Only support ViT-B/32 now'
        self.backbone = backbone
        self.clip_model = load(self.backbone, 'cpu')  # avoid saving clip weights
        self.model_type = model_type

        self.default_mean = torch.Tensor(OPENAI_CLIP_MEAN).view(1, 3, 1, 1)
        self.default_std = torch.Tensor(OPENAI_CLIP_STD).view(1, 3, 1, 1)

        self.clip_model.logit_scale.requires_grad = False

        self.step = step
        self.num_patch = num_patch

        if pretrained_model_path is None and pretrained:
            url_key = 'koniq' if isinstance(pretrained, bool) else pretrained
            pretrained_model_path = default_model_urls[url_key]
        if pretrained_model_path is not None:
            load_pretrained_network(self, pretrained_model_path, True, 'params')

        if pretrained == 'mix':
            self.mtl = True
            text_feat_cache_path = os.path.join(
                DEFAULT_CACHE_DIR, 'liqe_text_feat_mix.pt'
            )
        else:
            self.mtl = mtl
            text_feat_cache_path = os.path.join(DEFAULT_CACHE_DIR, 'liqe_text_feat.pt')

        if os.path.exists(text_feat_cache_path):
            self.text_features = torch.load(
                text_feat_cache_path, map_location='cpu', weights_only=False
            )
        else:
            print(
                f'Generating text features for LIQE model, will be cached at {text_feat_cache_path}.'
            )
            if self.mtl:
                self.joint_texts = torch.cat(
                    [
                        clip.tokenize(
                            f'a photo of a {c} with {d} artifacts, which is of {q} quality'
                        )
                        for q, c, d in product(qualitys, scenes, dists_map)
                    ]
                )
            else:
                self.joint_texts = torch.cat(
                    [clip.tokenize(f'a photo with {c} quality') for c in qualitys]
                )

            self.text_features = self.get_text_features(self.joint_texts)
            torch.save(self.text_features.to('cpu'), text_feat_cache_path)

    def get_text_features(self, x):
        """Encode and normalize text features for prompt set."""
        device = next(self.clip_model.parameters()).device
        text_features = self.clip_model.encode_text(x.to(device))
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        return text_features

    def forward(self, x):
        """Predict LIQE quality score.

        Args:
            x (torch.Tensor): Input tensor with shape ``(N, 3, H, W)``.

        Returns:
            torch.Tensor: Predicted quality scores with shape ``(N, 1)``.

        Raises:
            AssertionError: If the short image side is smaller than ``224``.
        """
        bs = x.size(0)
        h = x.size(2)
        w = x.size(3)

        assert (h >= 224) & (w >= 224), (
            'Short side is less than 224, try upsampling the original image'
        )
        # preprocess image
        x = (x - self.default_mean.to(x)) / self.default_std.to(x)

        x = (
            x.unfold(2, 224, self.step)
            .unfold(3, 224, self.step)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(bs, -1, 3, 224, 224)
        )

        if x.size(1) < self.num_patch:
            num_patch = x.size(1)
        else:
            num_patch = self.num_patch

        if self.training:
            sel = torch.randint(low=0, high=x.size(1), size=(num_patch,))
        else:
            sel_step = max(1, x.size(1) // num_patch)
            sel = torch.zeros(num_patch)
            for i in range(num_patch):
                sel[i] = sel_step * i
            sel = sel.long()
        x = x[:, sel, ...]
        x = x.reshape(bs, num_patch, x.shape[2], x.shape[3], x.shape[4])

        text_features = self.text_features.to(x)
        x = x.view(bs * x.size(1), x.size(2), x.size(3), x.size(4))
        image_features = self.clip_model.encode_image(x, pos_embedding=True)
        # normalized features
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        # cosine similarity as logits
        logit_scale = self.clip_model.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()

        logits_per_image = logits_per_image.view(bs, num_patch, -1)
        logits_per_image = logits_per_image.mean(1)
        logits_per_image = F.softmax(logits_per_image, dim=1)

        if self.mtl:
            logits_per_image = logits_per_image.view(
                -1, len(qualitys), len(scenes), len(dists_map)
            )
            logits_quality = logits_per_image.sum(3).sum(2)
        else:
            logits_per_image = logits_per_image.view(-1, len(qualitys))
            logits_quality = logits_per_image

        quality = (
            1 * logits_quality[:, 0]
            + 2 * logits_quality[:, 1]
            + 3 * logits_quality[:, 2]
            + 4 * logits_quality[:, 3]
            + 5 * logits_quality[:, 4]
        )
        return quality.unsqueeze(1)
