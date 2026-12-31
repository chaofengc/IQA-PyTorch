"""Image transforms for IQA datasets."""

import cv2
import random
from PIL import Image
from collections.abc import Sequence

import torch
import torchvision.transforms as tf
import torchvision.transforms.functional as F
from pyiqa.archs.arch_util import to_2tuple


def transform_mapping(key, args):
    """Return transform instances matching the given transform key.

    Args:
        key (str): Name of the transform.
        args: Transform arguments; a mapping is passed as keyword arguments.

    Returns:
        list: Instantiated transforms, or an empty list for unknown keys.
    """
    transform_classes = {
        'random_crop': PairedRandomCrop,
        'center_crop': PairedCenterCrop,
        'resize': PairedResize,
        'adaptive_resize': PairedAdaptiveResize,
        'random_square_resize': PairedRandomSquareResize,
        'random_arp_resize': PairedRandomARPResize,
        'ada_pad': PairedAdaptivePadding,
        'rot90': PairedRandomRot90,
        'randomerase': PairedRandomErasing,
    }

    if key in transform_classes:
        transform = transform_classes[key]
        return [transform(**args) if isinstance(args, dict) else transform(args)]
    elif key == 'hflip' and args:
        return [PairedRandomHorizontalFlip()]
    elif key == 'vflip' and args:
        return [PairedRandomVerticalFlip()]
    elif key == 'totensor':
        return [PairedToTensor()]
    else:
        return []


def _is_pair(x):
    if isinstance(x, (tuple, list)) and len(x) >= 2:
        return True


class PairedToTensor(tf.ToTensor):
    """Convert paired images to tensors."""

    def to_tensor(self, x):
        """Convert a single image to a tensor, passing tensors through.

        Args:
            x: Image or tensor to convert.

        Returns:
            torch.Tensor: Converted tensor.
        """
        if isinstance(x, torch.Tensor):
            return x
        else:
            return super().__call__(x)

    def __call__(self, imgs):
        """Convert paired images or a single image to tensors.

        Args:
            imgs: Image or list of images to convert.

        Returns:
            list[torch.Tensor] | torch.Tensor: Converted image(s).
        """
        if _is_pair(imgs):
            for i in range(len(imgs)):
                imgs[i] = self.to_tensor(imgs[i])
            return imgs
        else:
            return self.to_tensor(imgs)


class PairedCenterCrop(tf.CenterCrop):
    """Apply center crop consistently to paired images."""

    def forward(self, imgs):
        """Center-crop paired images or a single image.

        Args:
            imgs: Image or list of images to crop.

        Returns:
            list | PIL.Image | None: Cropped image(s).
        """
        if _is_pair(imgs):
            for i in range(len(imgs)):
                imgs[i] = super().forward(imgs[i])
            return imgs
        elif isinstance(imgs, Image.Image):
            return super().forward(imgs)


class PairedRandomCrop(tf.RandomCrop):
    """Apply random crop consistently to paired images."""

    def _pad(self, img):
        if self.padding is not None:
            img = F.pad(img, self.padding, self.fill, self.padding_mode)

        width, height = img.size
        # pad the width if needed
        if self.pad_if_needed and width < self.size[1]:
            padding = [self.size[1] - width, 0]
            img = F.pad(img, padding, self.fill, self.padding_mode)
        # pad the height if needed
        if self.pad_if_needed and height < self.size[0]:
            padding = [0, self.size[0] - height]
            img = F.pad(img, padding, self.fill, self.padding_mode)
        return img

    def forward(self, imgs):
        """Randomly crop paired images using the same crop position.

        Args:
            imgs: Image or list of images to crop.

        Returns:
            list | PIL.Image | None: Cropped image(s).
        """
        if _is_pair(imgs):
            for i in range(len(imgs)):
                imgs[i] = self._pad(imgs[i])
            # use the same crop position for all the images
            top, left, h, w = self.get_params(imgs[0], self.size)
            for i in range(len(imgs)):
                imgs[i] = F.crop(imgs[i], top, left, h, w)
            return imgs
        elif isinstance(imgs, Image.Image):
            return super().forward(imgs)


class PairedRandomErasing(tf.RandomErasing):
    """Apply random erasing consistently to paired images."""

    def forward(self, imgs):
        """Randomly erase the same region from paired images.

        Args:
            imgs: Image tensor or list of image tensors to erase from.

        Returns:
            list[torch.Tensor] | torch.Tensor: Erased image(s).
        """
        if _is_pair(imgs):
            if torch.rand(1) < self.p:
                # cast self.value to script acceptable type
                if isinstance(self.value, (int, float)):
                    value = [self.value]
                elif isinstance(self.value, str):
                    value = None
                elif isinstance(self.value, tuple):
                    value = list(self.value)
                else:
                    value = self.value

                if value is not None and len(value) not in (1, imgs[0].shape[-3]):
                    raise ValueError(
                        'If value is a sequence, it should have either a single value or '
                        f'{imgs[0].shape[-3]} (number of input channels)'
                    )

                x, y, h, w, v = self.get_params(
                    imgs[0], scale=self.scale, ratio=self.ratio, value=value
                )
                for i in range(len(imgs)):
                    imgs[i] = F.erase(imgs[i], x, y, h, w, v, self.inplace)
            return imgs
        # random erasing works on tensors, not on PIL images
        return super().forward(imgs)


class PairedRandomHorizontalFlip(tf.RandomHorizontalFlip):
    """Apply random horizontal flip consistently to paired images."""

    def forward(self, imgs):
        """Randomly flip paired images horizontally with the same decision.

        Args:
            imgs: Image or list of images to flip.

        Returns:
            list | PIL.Image | None: Flipped image(s).
        """
        if _is_pair(imgs):
            if torch.rand(1) < self.p:
                for i in range(len(imgs)):
                    imgs[i] = F.hflip(imgs[i])
            return imgs
        elif isinstance(imgs, Image.Image):
            return super().forward(imgs)


class PairedRandomVerticalFlip(tf.RandomVerticalFlip):
    """Apply random vertical flip consistently to paired images."""

    def forward(self, imgs):
        """Randomly flip paired images vertically with the same decision.

        Args:
            imgs: Image or list of images to flip.

        Returns:
            list | PIL.Image | None: Flipped image(s).
        """
        if _is_pair(imgs):
            if torch.rand(1) < self.p:
                for i in range(len(imgs)):
                    imgs[i] = F.vflip(imgs[i])
            return imgs
        elif isinstance(imgs, Image.Image):
            return super().forward(imgs)


class PairedRandomRot90(torch.nn.Module):
    """Apply random 90-degree rotation consistently to paired images."""

    def __init__(self, p=0.5):
        """Initialize the transform.

        Args:
            p (float): Probability of rotating. Default: 0.5.
        """
        super().__init__()
        self.p = p

    def forward(self, imgs):
        """Randomly rotate paired images by 90 degrees with the same decision.

        Args:
            imgs: Image or list of images to rotate.

        Returns:
            list | PIL.Image | None: Rotated image(s).
        """
        if _is_pair(imgs):
            if torch.rand(1) < self.p:
                for i in range(len(imgs)):
                    imgs[i] = F.rotate(imgs[i], 90)
            return imgs
        elif isinstance(imgs, Image.Image):
            if torch.rand(1) < self.p:
                imgs = F.rotate(imgs, 90)
            return imgs


class PairedResize(tf.Resize):
    """Apply resize consistently to paired images."""

    def forward(self, imgs):
        """Resize paired images or a single image.

        Args:
            imgs: Image or list of images to resize.

        Returns:
            list | PIL.Image | None: Resized image(s).
        """
        if _is_pair(imgs):
            for i in range(len(imgs)):
                imgs[i] = super().forward(imgs[i])
            return imgs
        elif isinstance(imgs, Image.Image):
            return super().forward(imgs)


class PairedAdaptiveResize(tf.Resize):
    """Apply aspect-ratio-preserving resize when necessary."""

    def forward(self, imgs):
        """Resize images whose shorter side is below the target size.

        Args:
            imgs: Image or list of images to resize.

        Returns:
            list | PIL.Image | None: Resized image(s).
        """
        if _is_pair(imgs):
            for i in range(len(imgs)):
                tmpimg = imgs[i]
                min_size = min(tmpimg.size)
                if min_size < self.size:
                    tmpimg = super().forward(tmpimg)
                imgs[i] = tmpimg
            return imgs
        elif isinstance(imgs, Image.Image):
            tmpimg = imgs
            min_size = min(tmpimg.size)
            if min_size < self.size:
                tmpimg = super().forward(tmpimg)
            return tmpimg


class PairedRandomARPResize(torch.nn.Module):
    """Randomly resize paired images while preserving aspect ratio."""

    def __init__(
        self, size_range, interpolation=tf.InterpolationMode.BILINEAR, antialias=None
    ):
        """Initialize the transform.

        Args:
            size_range (Sequence[int]): Inclusive range of random sizes.
            interpolation: Interpolation mode for resizing.
            antialias: Antialiasing flag. Default: None.
        """
        super().__init__()
        self.interpolation = interpolation
        self.antialias = antialias
        self.size_range = size_range
        if not (isinstance(size_range, Sequence) and len(size_range) == 2):
            raise TypeError(
                f'size_range should be sequence with 2 int. Got {size_range} with {type(size_range)}'
            )

    def forward(self, imgs):
        """Randomly resize paired images to the same size.

        Args:
            imgs: Image or list of images to resize.

        Returns:
            list | PIL.Image | None: Resized image(s).
        """
        min_size, max_size = sorted(self.size_range)
        target_size = random.randint(min_size, max_size)
        if _is_pair(imgs):
            for i in range(len(imgs)):
                imgs[i] = F.resize(imgs[i], target_size, self.interpolation)
            return imgs
        elif isinstance(imgs, Image.Image):
            return F.resize(imgs, target_size, self.interpolation)


class PairedRandomSquareResize(torch.nn.Module):
    """Randomly resize paired images to a square size."""

    def __init__(
        self, size_range, interpolation=tf.InterpolationMode.BILINEAR, antialias=None
    ):
        """Initialize the transform.

        Args:
            size_range (Sequence[int]): Inclusive range of random sizes.
            interpolation: Interpolation mode for resizing.
            antialias: Antialiasing flag. Default: None.
        """
        super().__init__()
        self.interpolation = interpolation
        self.antialias = antialias
        self.size_range = size_range
        if not (isinstance(size_range, Sequence) and len(size_range) == 2):
            raise TypeError(
                f'size_range should be sequence with 2 int. Got {size_range} with {type(size_range)}'
            )

    def forward(self, imgs):
        """Randomly resize paired images to the same square size.

        Args:
            imgs: Image or list of images to resize.

        Returns:
            list | PIL.Image | None: Resized image(s).
        """
        min_size, max_size = sorted(self.size_range)
        target_size = random.randint(min_size, max_size)
        target_size = (target_size, target_size)
        if _is_pair(imgs):
            for i in range(len(imgs)):
                imgs[i] = F.resize(imgs[i], target_size, self.interpolation)
            return imgs
        elif isinstance(imgs, Image.Image):
            return F.resize(imgs, target_size, self.interpolation)


class PairedAdaptivePadding(torch.nn.Module):
    """Pad paired images adaptively to a target size."""

    def __init__(self, target_size, fill=0, padding_mode='constant'):
        """Initialize the transform.

        Args:
            target_size (int | tuple[int, int]): Target spatial size.
            fill: Fill value used for padding. Default: 0.
            padding_mode (str): Padding mode. Default: 'constant'.
        """
        super().__init__()
        self.target_size = to_2tuple(target_size)
        self.fill = fill
        self.padding_mode = padding_mode

    def get_padding(self, x):
        """Compute symmetric padding for a single image.

        Args:
            x: PIL image used to compute the padding.

        Returns:
            tuple[int, int, int, int]: Padding as (left, top, right, bottom).
        """
        w, h = x.size
        th, tw = self.target_size
        assert th >= h and tw >= w, (
            f'Target size {self.target_size} should be larger than image size ({h}, {w})'
        )
        pad_row = th - h
        pad_col = tw - w
        pad_l, pad_r, pad_t, pad_b = (
            pad_col // 2,
            pad_col - pad_col // 2,
            pad_row // 2,
            pad_row - pad_row // 2,
        )
        return (pad_l, pad_t, pad_r, pad_b)

    def forward(self, imgs):
        """Pad paired images or a single image to the target size.

        Args:
            imgs: Image or list of images to pad.

        Returns:
            list | PIL.Image | None: Padded image(s).
        """
        if _is_pair(imgs):
            for i in range(len(imgs)):
                padding = self.get_padding(imgs[i])
                imgs[i] = F.pad(imgs[i], padding, self.fill, self.padding_mode)
            return imgs
        elif isinstance(imgs, Image.Image):
            padding = self.get_padding(imgs)
            imgs = F.pad(imgs, padding, self.fill, self.padding_mode)
            return imgs


def mod_crop(img, scale):
    """Mod crop images, used during testing.

    Args:
        img (ndarray): Input image.
        scale (int): Scale factor.

    Returns:
        ndarray: Result image.
    """
    img = img.copy()
    if img.ndim in (2, 3):
        h, w = img.shape[0], img.shape[1]
        h_remainder, w_remainder = h % scale, w % scale
        img = img[: h - h_remainder, : w - w_remainder, ...]
    else:
        raise ValueError(f'Wrong img ndim: {img.ndim}.')
    return img


def augment(imgs, hflip=True, rotation=True, flows=None, return_status=False):
    """Augment: horizontal flips OR rotate (0, 90, 180, 270 degrees).

    We use vertical flip and transpose for rotation implementation.
    All the images in the list use the same augmentation.

    Args:
        imgs (list[ndarray] | ndarray): Images to be augmented. If the input
            is an ndarray, it will be transformed to a list.
        hflip (bool): Horizontal flip. Default: True.
        rotation (bool): Rotation. Default: True.
        flows (list[ndarray]): Flows to be augmented. If the input is an
            ndarray, it will be transformed to a list.
            Dimension is (h, w, 2). Default: None.
        return_status (bool): Return the status of flip and rotation.
            Default: False.

    Returns:
        list[ndarray] | ndarray: Augmented images and flows. If returned
            results only have one element, just return ndarray.
    """
    hflip = hflip and random.random() < 0.5
    vflip = rotation and random.random() < 0.5
    rot90 = rotation and random.random() < 0.5

    def _augment(img):
        if hflip:  # horizontal
            cv2.flip(img, 1, img)
        if vflip:  # vertical
            cv2.flip(img, 0, img)
        if rot90:
            img = img.transpose(1, 0, 2)
        return img

    def _augment_flow(flow):
        if hflip:  # horizontal
            cv2.flip(flow, 1, flow)
            flow[:, :, 0] *= -1
        if vflip:  # vertical
            cv2.flip(flow, 0, flow)
            flow[:, :, 1] *= -1
        if rot90:
            flow = flow.transpose(1, 0, 2)
            flow = flow[:, :, [1, 0]]
        return flow

    if not isinstance(imgs, list):
        imgs = [imgs]
    imgs = [_augment(img) for img in imgs]
    if len(imgs) == 1:
        imgs = imgs[0]

    if flows is not None:
        if not isinstance(flows, list):
            flows = [flows]
        flows = [_augment_flow(flow) for flow in flows]
        if len(flows) == 1:
            flows = flows[0]
        return imgs, flows
    else:
        if return_status:
            return imgs, (hflip, vflip, rot90)
        else:
            return imgs


def img_rotate(img, angle, center=None, scale=1.0):
    """Rotate image.

    Args:
        img (ndarray): Image to be rotated.
        angle (float): Rotation angle in degrees. Positive values mean
            counter-clockwise rotation.
        center (tuple[int]): Rotation center. If the center is None,
            initialize it as the center of the image. Default: None.
        scale (float): Isotropic scale factor. Default: 1.0.

    Returns:
        ndarray: Rotated image.
    """
    (h, w) = img.shape[:2]

    if center is None:
        center = (w // 2, h // 2)

    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    rotated_img = cv2.warpAffine(img, matrix, (w, h))
    return rotated_img
