"""Built-in RetinaFace detection and face alignment for TOPIQ face metrics.

The detector and 5-point alignment logic are adapted from facexlib
(https://github.com/xinntao/facexlib) so TOPIQ face metrics do not require the
external facexlib package. The weights and preprocessing match facexlib's
`retinaface_resnet50` pipeline.
"""

from itertools import product
from math import ceil

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops import nms as torchvision_nms

from pyiqa.utils.download_util import DEFAULT_CACHE_DIR, load_file_from_url


_RETINAFACE_RESNET50_CFG = {
    'name': 'Resnet50',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'variance': [0.1, 0.2],
    'clip': False,
    'return_layers': {'layer2': 1, 'layer3': 2, 'layer4': 3},
    'in_channel': 256,
    'out_channel': 256,
}

_RETINAFACE_RESNET50_URL = (
    'https://github.com/xinntao/facexlib/releases/download/v0.1.0/'
    'detection_Resnet50_Final.pth'
)

# Standard 5 landmarks for FFHQ faces at 512 x 512 resolution.
_FFHQ_512_LANDMARKS = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ]
)


def _conv_bn(inp, oup, stride=1, leaky=0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


def _conv_bn_no_relu(inp, oup, stride):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
    )


def _conv_bn1x1(inp, oup, stride, leaky=0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, stride, padding=0, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


class _SSH(nn.Module):
    """Signature module with 3x3, 5x5, and 7x7 receptive branches."""

    def __init__(self, in_channel, out_channel):
        super().__init__()
        assert out_channel % 4 == 0
        leaky = 0.1 if out_channel <= 64 else 0
        self.conv3X3 = _conv_bn_no_relu(in_channel, out_channel // 2, stride=1)

        self.conv5X5_1 = _conv_bn(in_channel, out_channel // 4, stride=1, leaky=leaky)
        self.conv5X5_2 = _conv_bn_no_relu(out_channel // 4, out_channel // 4, stride=1)

        self.conv7X7_2 = _conv_bn(out_channel // 4, out_channel // 4, stride=1, leaky=leaky)
        self.conv7x7_3 = _conv_bn_no_relu(out_channel // 4, out_channel // 4, stride=1)

    def forward(self, input):
        """Apply the three parallel receptive-field branches and concatenate."""
        conv3X3 = self.conv3X3(input)

        conv5X5_1 = self.conv5X5_1(input)
        conv5X5 = self.conv5X5_2(conv5X5_1)

        conv7X7_2 = self.conv7X7_2(conv5X5_1)
        conv7X7 = self.conv7x7_3(conv7X7_2)

        out = torch.cat([conv3X3, conv5X5, conv7X7], dim=1)
        return F.relu(out)


class _FPN(nn.Module):
    """Feature pyramid network over the ResNet stage2-stage4 outputs."""

    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        leaky = 0.1 if out_channels <= 64 else 0
        self.output1 = _conv_bn1x1(in_channels_list[0], out_channels, stride=1, leaky=leaky)
        self.output2 = _conv_bn1x1(in_channels_list[1], out_channels, stride=1, leaky=leaky)
        self.output3 = _conv_bn1x1(in_channels_list[2], out_channels, stride=1, leaky=leaky)

        self.merge1 = _conv_bn(out_channels, out_channels, leaky=leaky)
        self.merge2 = _conv_bn(out_channels, out_channels, leaky=leaky)

    def forward(self, inputs):
        """Fuse the three backbone feature maps from coarse to fine."""
        output1 = self.output1(inputs[0])
        output2 = self.output2(inputs[1])
        output3 = self.output3(inputs[2])

        up3 = F.interpolate(output3, size=[output2.size(2), output2.size(3)], mode='nearest')
        output2 = self.merge2(output2 + up3)

        up2 = F.interpolate(output2, size=[output1.size(2), output1.size(3)], mode='nearest')
        output1 = self.merge1(output1 + up2)

        return [output1, output2, output3]


class _ClassHead(nn.Module):
    """Predict per-anchor face/background classification logits."""

    def __init__(self, inchannels=512, num_anchors=3):
        super().__init__()
        self.num_anchors = num_anchors
        self.conv1x1 = nn.Conv2d(
            inchannels, self.num_anchors * 2, kernel_size=(1, 1), stride=1, padding=0
        )

    def forward(self, x):
        """Return classification logits as ``(B, num_priors, 2)``."""
        out = self.conv1x1(x)
        out = out.permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, 2)


class _BboxHead(nn.Module):
    """Predict per-anchor bounding-box regressions."""

    def __init__(self, inchannels=512, num_anchors=3):
        super().__init__()
        self.conv1x1 = nn.Conv2d(
            inchannels, num_anchors * 4, kernel_size=(1, 1), stride=1, padding=0
        )

    def forward(self, x):
        """Return box regressions as ``(B, num_priors, 4)``."""
        out = self.conv1x1(x)
        out = out.permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, 4)


class _LandmarkHead(nn.Module):
    """Predict per-anchor 5-point facial landmark offsets."""

    def __init__(self, inchannels=512, num_anchors=3):
        super().__init__()
        self.conv1x1 = nn.Conv2d(
            inchannels, num_anchors * 10, kernel_size=(1, 1), stride=1, padding=0
        )

    def forward(self, x):
        """Return landmark regressions as ``(B, num_priors, 10)``."""
        out = self.conv1x1(x)
        out = out.permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, 10)


def _make_class_head(fpn_num=3, inchannels=64, anchor_num=2):
    return nn.ModuleList([_ClassHead(inchannels, anchor_num) for _ in range(fpn_num)])


def _make_bbox_head(fpn_num=3, inchannels=64, anchor_num=2):
    return nn.ModuleList([_BboxHead(inchannels, anchor_num) for _ in range(fpn_num)])


def _make_landmark_head(fpn_num=3, inchannels=64, anchor_num=2):
    return nn.ModuleList([_LandmarkHead(inchannels, anchor_num) for _ in range(fpn_num)])


class _PriorBox:
    """Generate RetinaFace anchor priors for one feature pyramid level set."""

    def __init__(self, cfg, image_size=None):
        self.min_sizes = cfg['min_sizes']
        self.steps = cfg['steps']
        self.clip = cfg['clip']
        self.image_size = image_size
        self.feature_maps = [
            [ceil(self.image_size[0] / step), ceil(self.image_size[1] / step)]
            for step in self.steps
        ]

    def forward(self):
        """Return anchors in center-width-height format as a ``(N, 4)`` tensor."""
        anchors = []
        for k, f in enumerate(self.feature_maps):
            min_sizes = self.min_sizes[k]
            for i, j in product(range(f[0]), range(f[1])):
                for min_size in min_sizes:
                    s_kx = min_size / self.image_size[1]
                    s_ky = min_size / self.image_size[0]
                    dense_cx = [x * self.steps[k] / self.image_size[1] for x in [j + 0.5]]
                    dense_cy = [y * self.steps[k] / self.image_size[0] for y in [i + 0.5]]
                    for cy, cx in product(dense_cy, dense_cx):
                        anchors += [cx, cy, s_kx, s_ky]

        output = torch.Tensor(anchors).view(-1, 4)
        if self.clip:
            output.clamp_(max=1, min=0)
        return output


def _decode(loc, priors, variances):
    """Decode bounding-box regressions relative to prior anchors."""
    boxes = torch.cat(
        (
            priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:],
            priors[:, 2:] * torch.exp(loc[:, 2:] * variances[1]),
        ),
        1,
    )
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def _decode_landm(pre, priors, variances):
    """Decode 5-point landmark regressions relative to prior anchors."""
    tmp = (
        priors[:, :2] + pre[:, :2] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 2:4] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 4:6] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 6:8] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 8:10] * variances[0] * priors[:, 2:],
    )
    return torch.cat(tmp, dim=1)


class RetinaFaceResNet50(nn.Module):
    """Detect faces and 5-point landmarks with the RetinaFace ResNet50 backbone."""

    def __init__(self, device=None):
        """Initialize the RetinaFace ResNet50 backbone, FPN, and prediction heads.

        Args:
            device (torch.device | str | None): Inference device. Defaults to
                CUDA when available, otherwise CPU.
        """
        super().__init__()
        self.device = (
            torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            if device is None
            else torch.device(device)
        )
        self.cfg = _RETINAFACE_RESNET50_CFG
        self.mean_tensor = torch.tensor(
            [[[[104.0]], [[117.0]], [[123.0]]]], device=self.device
        )

        backbone = models.resnet50(weights=None)
        self.body = IntermediateLayerGetter(backbone, self.cfg['return_layers'])
        in_channels = self.cfg['in_channel']
        in_channels_list = [in_channels * 2, in_channels * 4, in_channels * 8]
        out_channels = self.cfg['out_channel']

        self.fpn = _FPN(in_channels_list, out_channels)
        self.ssh1 = _SSH(out_channels, out_channels)
        self.ssh2 = _SSH(out_channels, out_channels)
        self.ssh3 = _SSH(out_channels, out_channels)
        self.ClassHead = _make_class_head(fpn_num=3, inchannels=out_channels)
        self.BboxHead = _make_bbox_head(fpn_num=3, inchannels=out_channels)
        self.LandmarkHead = _make_landmark_head(fpn_num=3, inchannels=out_channels)

        self.to(self.device)
        self.eval()

    def forward(self, inputs):
        """Predict box regressions, class probabilities, and landmark regressions."""
        features = list(self.body(inputs).values())
        fpn = self.fpn(features)
        features = [self.ssh1(fpn[0]), self.ssh2(fpn[1]), self.ssh3(fpn[2])]

        bbox_regressions = torch.cat(
            [self.BboxHead[i](feature) for i, feature in enumerate(features)], dim=1
        )
        classifications = torch.cat(
            [self.ClassHead[i](feature) for i, feature in enumerate(features)], dim=1
        )
        ldm_regressions = torch.cat(
            [self.LandmarkHead[i](feature) for i, feature in enumerate(features)], dim=1
        )
        return bbox_regressions, F.softmax(classifications, dim=-1), ldm_regressions

    def detect_faces(self, image, conf_threshold=0.97, nms_threshold=0.4):
        """Detect faces in a BGR image and return boxes, scores, and landmarks.

        Args:
            image (np.ndarray): Input BGR image with shape ``(H, W, 3)``.
            conf_threshold (float): Minimum face confidence score.
            nms_threshold (float): IoU threshold used for non-maximum suppression.

        Returns:
            np.ndarray: Array of shape ``(N, 15)`` with each row containing
            ``[x1, y1, x2, y2, score, x0, y0, ..., x4, y4]``.
        """
        image = image.astype(np.float32)
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        image = torch.from_numpy(image).unsqueeze(0)
        height, width = image.shape[2:]

        scale = torch.tensor(
            [width, height, width, height], dtype=torch.float32, device=self.device
        )
        scale1 = torch.tensor(
            [width, height] * 5, dtype=torch.float32, device=self.device
        )

        image = image.to(self.device) - self.mean_tensor
        with torch.no_grad():
            loc, conf, landmarks = self(image)
            priors = _PriorBox(self.cfg, image_size=image.shape[2:]).forward().to(
                self.device
            )

        boxes = _decode(loc.data.squeeze(0), priors.data, self.cfg['variance'])
        boxes = (boxes * scale).cpu().numpy()
        scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
        landmarks = _decode_landm(
            landmarks.squeeze(0), priors, self.cfg['variance']
        )
        landmarks = (landmarks * scale1).cpu().numpy()

        inds = np.where(scores > conf_threshold)[0]
        boxes, landmarks, scores = boxes[inds], landmarks[inds], scores[inds]

        order = scores.argsort()[::-1]
        boxes, landmarks, scores = boxes[order], landmarks[order], scores[order]

        if len(boxes) == 0:
            return np.zeros((0, 15), dtype=np.float32)

        dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
        keep = torchvision_nms(
            torch.from_numpy(dets[:, :4]), torch.from_numpy(dets[:, 4]), nms_threshold
        ).tolist()
        dets, landmarks = dets[keep, :], landmarks[keep]
        return np.concatenate((dets, landmarks), axis=1)


def _load_retinaface_resnet50(device, model_rootpath=None):
    model = RetinaFaceResNet50(device=device)
    model_path = load_file_from_url(
        _RETINAFACE_RESNET50_URL,
        model_dir=model_rootpath or DEFAULT_CACHE_DIR,
    )
    state_dict = torch.load(model_path, map_location='cpu')
    state_dict = {
        key[7:] if key.startswith('module.') else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


class FaceAlignmentHelper:
    """Detect the center face and align it to a canonical square crop.

    Args:
        face_size (int): Output face crop size in pixels.
        model_rootpath (str | None): Cache directory for RetinaFace weights.
        device (torch.device | str | None): Detector device. Defaults to CUDA
            when available, otherwise CPU.
    """

    def __init__(self, face_size=512, model_rootpath=None, device=None):
        """Initialize the helper and load the RetinaFace ResNet50 weights.

        Args:
            face_size (int): Output face crop size in pixels.
            model_rootpath (str | None): Cache directory for RetinaFace weights.
            device (torch.device | str | None): Inference device. Defaults to
                CUDA when available, otherwise CPU.
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device(device)
        self.face_size = face_size
        self.face_template = _FFHQ_512_LANDMARKS * (face_size / 512.0)
        self.face_det = _load_retinaface_resnet50(self.device, model_rootpath)

    def align_center_face(
        self, input_img_bgr, conf_threshold=0.97, eye_dist_threshold=5.0
    ):
        """Detect, select, and warp the center face from a BGR image.

        Args:
            input_img_bgr (np.ndarray): Input BGR image with shape ``(H, W, 3)``.
            conf_threshold (float): Minimum face confidence score.
            eye_dist_threshold (float): Minimum inter-eye distance in pixels.

        Returns:
            np.ndarray | None: Aligned BGR face crop of shape
            ``(face_size, face_size, 3)``, or ``None`` when no face is found.
        """
        detections = self.face_det.detect_faces(
            input_img_bgr, conf_threshold=conf_threshold
        )
        landmarks_list = []
        det_faces = []
        for bbox in detections:
            eye_dist = np.linalg.norm([bbox[5] - bbox[7], bbox[6] - bbox[8]])
            if eye_dist_threshold is not None and eye_dist < eye_dist_threshold:
                continue
            landmarks_list.append(
                np.array([[bbox[i], bbox[i + 1]] for i in range(5, 15, 2)])
            )
            det_faces.append(bbox[0:5])

        if not det_faces:
            return None

        height, width = input_img_bgr.shape[:2]
        center = np.array([width / 2.0, height / 2.0])
        face_centers = np.array(
            [
                [(face[0] + face[2]) / 2.0, (face[1] + face[3]) / 2.0]
                for face in det_faces
            ]
        )
        center_idx = int(np.argmin(np.linalg.norm(face_centers - center, axis=1)))

        affine = cv2.estimateAffinePartial2D(
            landmarks_list[center_idx], self.face_template, method=cv2.LMEDS
        )[0]
        return cv2.warpAffine(
            input_img_bgr,
            affine,
            (self.face_size, self.face_size),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(135, 133, 132),
        )
