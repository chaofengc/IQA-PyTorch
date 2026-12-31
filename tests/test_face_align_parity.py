"""Compare RetinaFace detections and aligned pixels with facexlib 0.3.0.

References were captured on CPU from FaceRestoreHelper with retinaface_resnet50,
512px crops, only_center_face=True and eye_dist_threshold=5. The inputs are
float32 BGR in [0, 255], as in TOPIQ. Store the original affine matrices so the
full reference crops can be reconstructed without shipping another model or
installing facexlib.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from pyiqa.archs.face_align import FaceAlignmentHelper


pytestmark = pytest.mark.network
IMAGES = Path(__file__).resolve().parents[1] / 'ResultsCalibra'


@pytest.fixture(scope='module')
def helper():
    return FaceAlignmentHelper(device='cpu')


@pytest.mark.parametrize(
    'folder, detection, affine',
    [
        (
            'ref_dir',
            [
                114.980377,
                13.412315,
                407.924042,
                361.940887,
                0.99964988,
                233.740387,
                126.754562,
                354.573029,
                153.917603,
                295.481110,
                231.880417,
                196.705475,
                252.003937,
                304.279449,
                276.469818,
            ],
            [
                [0.934130314, 0.273984106, -59.18412037],
                [-0.273984106, 0.934130314, 188.73498998],
            ],
        ),
        (
            'dist_dir',
            [
                119.904800,
                18.580833,
                409.015015,
                358.771667,
                0.99967933,
                236.946014,
                128.534332,
                353.094299,
                151.780685,
                297.928345,
                231.353699,
                200.242218,
                251.783875,
                304.618164,
                271.885559,
            ],
            [
                [0.959863569, 0.267806045, -66.26542768],
                [-0.267806045, 0.959863569, 183.18926285],
            ],
        ),
    ],
)
def test_facexlib_detection_and_crop(helper, folder, detection, affine):
    image = cv2.imread(str(IMAGES / folder / 'I04.bmp')).astype(np.float32)
    actual = helper.face_det.detect_faces(image)
    assert actual.shape == (1, 15)
    # Allow subpixel variation from CPU convolution kernels across platforms.
    np.testing.assert_allclose(actual[0], detection, rtol=0, atol=0.05)
    assert actual[0, 4] == pytest.approx(detection[4], abs=1e-5)

    expected = cv2.warpAffine(
        image, np.array(affine), (512, 512), borderValue=(135, 133, 132)
    )
    crop = helper.align_center_face(image)
    assert crop.shape == expected.shape
    assert np.abs(crop - expected).mean() < 0.1


def test_facexlib_no_face(helper):
    image = cv2.imread(str(IMAGES / 'ref_dir' / 'I03.bmp')).astype(np.float32)
    assert helper.align_center_face(image) is None
