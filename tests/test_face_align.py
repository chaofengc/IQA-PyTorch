"""Tests for the built-in RetinaFace face alignment helper."""

from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from pyiqa.archs import face_align, topiq_arch
from pyiqa.archs.face_align import FaceAlignmentHelper


def _make_detection(landmarks, score=0.99):
    """Build one RetinaFace-style detection row from 5 landmarks."""
    points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return np.concatenate(([x1, y1, x2, y2, score], points.reshape(-1)))


def test_align_center_face_selects_center_face_and_warps(monkeypatch):
    """Test that the center face is selected and warped to the template crop."""
    left_landmarks = [[10, 20], [30, 20], [20, 35], [12, 50], [28, 50]]
    center_landmarks = [[60, 30], [80, 30], [70, 45], [62, 60], [78, 60]]
    detections = np.stack(
        [_make_detection(left_landmarks), _make_detection(center_landmarks)]
    )

    class FakeDetector:
        """Fake detector returning predetermined face detections."""

        def detect_faces(self, image, conf_threshold=0.97, nms_threshold=0.4):
            """Return the configured detections."""
            return detections

    monkeypatch.setattr(
        face_align,
        '_load_retinaface_resnet50',
        lambda device, model_rootpath=None: FakeDetector(),
    )
    helper = FaceAlignmentHelper(face_size=64, device='cpu')

    image = np.zeros((120, 140, 3), dtype=np.uint8)
    image[..., 1] = 120
    result = helper.align_center_face(image)

    affine = cv2.estimateAffinePartial2D(
        np.asarray(center_landmarks, dtype=np.float32),
        helper.face_template,
        method=cv2.LMEDS,
    )[0]
    expected = cv2.warpAffine(
        image,
        affine,
        (64, 64),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(135, 133, 132),
    )
    assert result.shape == (64, 64, 3)
    np.testing.assert_array_equal(result, expected)


def test_align_center_face_returns_none_without_face(monkeypatch):
    """Test that no detections produce ``None``."""

    class EmptyDetector:
        """Fake detector returning no faces."""

        def detect_faces(self, image, conf_threshold=0.97, nms_threshold=0.4):
            """Return an empty detection array."""
            return np.zeros((0, 15), dtype=np.float32)

    monkeypatch.setattr(
        face_align,
        '_load_retinaface_resnet50',
        lambda device, model_rootpath=None: EmptyDetector(),
    )
    helper = FaceAlignmentHelper(face_size=64, device='cpu')
    result = helper.align_center_face(np.zeros((32, 32, 3), dtype=np.uint8))
    assert result is None


def test_align_center_face_filters_small_faces(monkeypatch):
    """Test that faces below the eye-distance threshold are skipped."""
    too_small = [[10, 10], [12, 10], [11, 12], [10, 14], [12, 14]]
    valid = [[60, 30], [80, 30], [70, 45], [62, 60], [78, 60]]
    detections = np.stack([_make_detection(too_small), _make_detection(valid)])

    class FakeDetector:
        """Fake detector returning one tiny face and one valid face."""

        def detect_faces(self, image, conf_threshold=0.97, nms_threshold=0.4):
            """Return the configured detections."""
            return detections

    monkeypatch.setattr(
        face_align,
        '_load_retinaface_resnet50',
        lambda device, model_rootpath=None: FakeDetector(),
    )
    helper = FaceAlignmentHelper(face_size=64, device='cpu')
    result = helper.align_center_face(
        np.zeros((120, 140, 3), dtype=np.uint8), eye_dist_threshold=5
    )
    assert result is not None
    assert (
        helper.align_center_face(
            np.zeros((120, 140, 3), dtype=np.uint8), eye_dist_threshold=50
        )
        is None
    )


def test_topiq_loads_face_detector_only_for_alignment_on_input_device(monkeypatch):
    """Keep detector weights off unused devices and reuse them across calls."""
    backbone = torch.nn.Identity()
    backbone.feature_info = Mock()
    backbone.feature_info.channels.return_value = [8, 16]
    monkeypatch.setattr(topiq_arch.timm, 'create_model', Mock(return_value=backbone))
    detector = Mock()
    detector.align_center_face.side_effect = lambda image: image
    factory = Mock(return_value=detector)
    monkeypatch.setattr(topiq_arch, 'FaceAlignmentHelper', factory)

    model = topiq_arch.CFANet(
        model_name='topiq_nr_cgfiqa_res50',
        use_ref=False,
        pretrained=False,
        align_crop_face=False,
        inter_dim=16,
    )
    model.forward_cross_attention = Mock(return_value=torch.ones(1, 1))
    image = torch.rand(1, 3, 32, 32)
    model(image)
    factory.assert_not_called()

    model.align_crop_face = True
    detector.device = image.device
    with pytest.warns(UserWarning, match='faces will be aligned'):
        model(image)
        model(image)
    factory.assert_called_once_with(
        face_size=512, model_rootpath=topiq_arch.DEFAULT_CACHE_DIR, device=image.device
    )
    assert detector.align_center_face.call_count == 2

    # Simulate a detector cached on a previous device without requiring a GPU.
    detector.device = torch.device('cuda:1')
    with pytest.warns(UserWarning, match='faces will be aligned'):
        model(image)
    assert factory.call_count == 2
    assert factory.call_args.kwargs['device'] == image.device
