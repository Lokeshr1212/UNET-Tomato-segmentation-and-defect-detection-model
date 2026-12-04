"""Preprocessing utilities for the tomato segmentation U-Net.

The trained checkpoint was produced by ``training/train_tomato_fruit_unet.py``
in the original AuraInspectAI project.  Its inference preprocessing is:

    BGR image -> RGB -> resize to 256x256 (INTER_LINEAR)
              -> float32 / 255 -> ImageNet mean/std -> CHW tensor

This module preserves that behaviour exactly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError


# These values are part of the trained model's preprocessing contract.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_IMAGE_SIZE = 256

ImageInput = Union[str, Path, np.ndarray, Image.Image]


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert a Pillow image to a contiguous OpenCV BGR array."""

    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(bgr)


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Validate an array and return a contiguous uint8 BGR image.

    Grayscale and BGRA inputs are accepted for convenience.  Floating point
    inputs in the range [0, 1] are scaled to [0, 255].  Other inputs are
    clipped and converted to uint8.
    """

    if image is None:
        raise ValueError("Input image is None.")

    if not isinstance(image, np.ndarray):
        raise TypeError(
            "Input image must be a NumPy array, a Pillow image or a file path. "
            f"Got {type(image).__name__}."
        )

    if image.size == 0:
        raise ValueError("Input image is empty.")

    array = image

    if array.ndim == 2:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
    elif array.ndim == 3:
        channels = array.shape[2]
        if channels == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
        elif channels == 3:
            pass
        else:
            raise ValueError(
                "Input image must have 1, 3 or 4 channels. "
                f"Got {channels}."
            )
    else:
        raise ValueError(
            "Input image must be a 2D grayscale or 3D colour array. "
            f"Got shape {array.shape}."
        )

    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating):
            finite = array[np.isfinite(array)]
            peak = float(finite.max()) if finite.size else 0.0
            if peak <= 1.0:
                array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(array)


def load_image(image: ImageInput) -> np.ndarray:
    """Load an image path, Pillow image or NumPy array as BGR uint8.

    Pillow is used for file loading so that Unicode Windows paths work.
    Raises ``FileNotFoundError`` for a missing path and ``ValueError`` for a
    file that exists but cannot be decoded.
    """

    if isinstance(image, (str, Path)):
        path = Path(image)

        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        try:
            with Image.open(path) as pil_image:
                return _pil_to_bgr(pil_image)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Could not read image file: {path}") from exc

    if isinstance(image, Image.Image):
        return _pil_to_bgr(image)

    return ensure_bgr(image)


def preprocess_image(
    image: ImageInput,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> torch.Tensor:
    """Convert an image to the ``(1, 3, S, S)`` float32 tensor.

    The normalisation and resize interpolation intentionally match the
    original training script and the original tomato test/evaluation scripts.
    """

    if int(image_size) <= 0:
        raise ValueError(f"image_size must be positive. Got {image_size}.")

    bgr = load_image(image)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(
        rgb,
        (int(image_size), int(image_size)),
        interpolation=cv2.INTER_LINEAR,
    )

    array = resized.astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    array = np.ascontiguousarray(array.transpose(2, 0, 1))

    tensor = torch.from_numpy(array).to(dtype=torch.float32)
    return tensor.unsqueeze(0)


def resize_probability_map(
    probabilities: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Resize a probability map to the original image size.

    The original tomato evaluation resized probabilities *before*
    thresholding, using bilinear interpolation.  Doing the same avoids the
    jagged edges produced by resizing a binary mask.
    """

    if probabilities.ndim != 2:
        raise ValueError(
            "Probability map must be 2D. "
            f"Got shape {probabilities.shape}."
        )

    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("width and height must be positive.")

    resized = cv2.resize(
        probabilities.astype(np.float32, copy=False),
        (int(width), int(height)),
        interpolation=cv2.INTER_LINEAR,
    )

    return np.asarray(resized, dtype=np.float32)


def threshold_probabilities(
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Return a ``uint8`` mask with values 0 and 255."""

    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"threshold must be in [0, 1]. Got {threshold}.")

    return (probabilities >= float(threshold)).astype(np.uint8) * 255
