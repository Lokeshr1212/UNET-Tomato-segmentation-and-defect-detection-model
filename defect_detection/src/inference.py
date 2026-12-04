"""Standalone inference interface for the tomato defect detection U-Net.

Example
-------
>>> from defect_detection.src.inference import TomatoDefectDetector
>>> model = TomatoDefectDetector()
>>> mask = model.predict("tomato.jpg")
>>> mask.shape
(480, 640)
>>> sorted(set(mask.ravel().tolist()))
[0, 255]

The output is a uint8 binary mask (0 = normal, 255 = visible defect) with the
same height and width as the input image.  The inference pipeline matches the
original AuraInspectAI ``vision/defect.py`` implementation:

    BGR -> RGB -> 256x256 INTER_AREA -> /255 (no mean/std)
        -> U-Net -> sigmoid -> bilinear resize to original size
        -> threshold at 0.5 -> restrict to fruit mask
        -> 3x3 open/close -> remove components below min_area
        -> restrict to fruit mask again

The original application always supplied a fruit mask from its segmentation
stage.  This standalone detector can be run without it (full-frame mask), but
pass the segmentation mask for the original integrated behaviour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch

from .model import DEFAULT_IMAGE_SIZE, DEFAULT_CHECKPOINT_PATH, load_model
from .preprocessing import (
    ImageInput,
    load_image,
    preprocess_image,
    resize_probability_map,
)


DEFAULT_THRESHOLD = 0.5
DEFAULT_MIN_AREA = 35


def resolve_device(
    device: Optional[Union[str, torch.device]] = None,
) -> torch.device:
    """Resolve ``None``/``"auto"`` to CUDA when available, else CPU."""

    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(device, str) and device.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved = torch.device(device)

    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available in this environment. "
            "Use device='cpu' or device='auto'."
        )

    return resolved


def prepare_fruit_mask(
    fruit_mask: Optional[np.ndarray],
    image_shape: Tuple[int, int],
) -> np.ndarray:
    """Return a binary uint8 fruit mask matching ``image_shape``.

    ``None`` means "use the whole image", which allows the defect model to be
    used independently of the segmentation pipeline.
    """

    height, width = int(image_shape[0]), int(image_shape[1])

    if fruit_mask is None:
        return np.full((height, width), 255, dtype=np.uint8)

    if not isinstance(fruit_mask, np.ndarray):
        raise TypeError(
            "fruit_mask must be a NumPy array or None. "
            f"Got {type(fruit_mask).__name__}."
        )

    mask = np.asarray(fruit_mask)

    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]

    if mask.ndim != 2:
        raise ValueError(f"fruit_mask must be 2D. Got shape {mask.shape}.")

    if mask.shape != (height, width):
        raise ValueError(
            "fruit_mask and image dimensions must match. "
            f"fruit_mask {mask.shape}, image {(height, width)}."
        )

    return np.where(mask > 0, 255, 0).astype(np.uint8)


def postprocess_defect_probabilities(
    probabilities: np.ndarray,
    fruit_mask: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    min_area: int = DEFAULT_MIN_AREA,
) -> np.ndarray:
    """Apply the original defect postprocessing chain.

    This is a direct preservation of ``vision/defect.py``:

    threshold -> AND fruit mask -> open -> close -> connected components
    -> remove components below ``min_area`` -> AND fruit mask.
    """

    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"threshold must be in [0, 1]. Got {threshold}.")

    if int(min_area) < 0:
        raise ValueError(f"min_area must be >= 0. Got {min_area}.")

    fruit_mask = np.where(fruit_mask > 0, 255, 0).astype(np.uint8)

    candidate = (
        probabilities >= float(threshold)
    ).astype(np.uint8) * 255

    candidate = cv2.bitwise_and(candidate, fruit_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate,
        connectivity=8,
    )

    defect_mask = np.zeros_like(candidate)

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= int(min_area):
            defect_mask[labels == label] = 255

    return cv2.bitwise_and(defect_mask, fruit_mask)


def calculate_defect_pct(
    fruit_mask: np.ndarray,
    defect_mask: np.ndarray,
) -> float:
    """Return the percentage of fruit pixels covered by defects."""

    if fruit_mask is None or defect_mask is None:
        return 0.0

    fruit = np.asarray(fruit_mask) > 0
    defects = np.asarray(defect_mask) > 0

    if fruit.shape != defects.shape:
        raise ValueError(
            "Fruit mask and defect mask dimensions must match. "
            f"{fruit.shape} vs {defects.shape}."
        )

    fruit_pixels = int(np.count_nonzero(fruit))
    if fruit_pixels == 0:
        return 0.0

    defect_pixels = int(np.count_nonzero(defects & fruit))
    return float(defect_pixels / fruit_pixels * 100.0)


class TomatoDefectDetector:
    """Load the trained tomato defect U-Net and run inference."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        image_size: Optional[int] = None,
        threshold: float = DEFAULT_THRESHOLD,
        min_area: int = DEFAULT_MIN_AREA,
    ) -> None:
        self.device = resolve_device(device)

        self.model, self.metadata = load_model(
            checkpoint_path=checkpoint_path or DEFAULT_CHECKPOINT_PATH,
            device=self.device,
        )

        checkpoint_size = self.metadata.get("image_size", DEFAULT_IMAGE_SIZE)
        self.image_size = int(image_size if image_size is not None else checkpoint_size)

        if self.image_size <= 0:
            raise ValueError(f"image_size must be positive. Got {self.image_size}.")

        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"threshold must be in [0, 1]. Got {threshold}.")

        if int(min_area) < 0:
            raise ValueError(f"min_area must be >= 0. Got {min_area}.")

        self.threshold = float(threshold)
        self.min_area = int(min_area)

    def _predict_array(self, image: np.ndarray) -> np.ndarray:
        """Run the network and return probabilities at original size."""

        height, width = image.shape[:2]

        tensor = preprocess_image(
            image,
            image_size=self.image_size,
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.sigmoid(logits)[0, 0]

        probabilities = probabilities.detach().cpu().numpy()

        return resize_probability_map(
            probabilities,
            width=width,
            height=height,
        )

    def predict_probabilities(self, image: ImageInput) -> np.ndarray:
        """Return the sigmoid probability map at the original image size."""

        bgr = load_image(image)
        return self._predict_array(bgr)

    def predict(
        self,
        image: ImageInput,
        fruit_mask: Optional[np.ndarray] = None,
        return_probabilities: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict a binary visible-defect mask.

        Parameters
        ----------
        image:
            File path, Pillow image or NumPy image (BGR, grayscale or BGRA).
        fruit_mask:
            Optional binary fruit mask.  When omitted, the whole image is
            treated as fruit.  Pass the output of ``TomatoSegmenter.predict``
            to reproduce the original AuraInspectAI integrated pipeline.
        return_probabilities:
            When True, return ``(mask, probability_map)``.

        Returns
        -------
        numpy.ndarray
            ``uint8`` mask with values 0 and 255 and shape ``(H, W)``.
        """

        bgr = load_image(image)
        height, width = bgr.shape[:2]

        fruit = prepare_fruit_mask(fruit_mask, (height, width))

        # The original detector returns an empty mask before running the
        # network when there are no fruit pixels.
        if cv2.countNonZero(fruit) == 0:
            empty_mask = np.zeros((height, width), dtype=np.uint8)
            empty_probabilities = np.zeros((height, width), dtype=np.float32)
            if return_probabilities:
                return empty_mask, empty_probabilities
            return empty_mask

        probabilities = self._predict_array(bgr)

        mask = postprocess_defect_probabilities(
            probabilities=probabilities,
            fruit_mask=fruit,
            threshold=self.threshold,
            min_area=self.min_area,
        )

        if return_probabilities:
            return mask, probabilities

        return mask

    def defect_percentage(
        self,
        fruit_mask: np.ndarray,
        defect_mask: np.ndarray,
    ) -> float:
        """Convenience wrapper around :func:`calculate_defect_pct`."""

        return calculate_defect_pct(fruit_mask, defect_mask)

    def visualize(
        self,
        image: ImageInput,
        mask: Optional[np.ndarray] = None,
        fruit_mask: Optional[np.ndarray] = None,
        alpha: float = 0.45,
        draw_contour: bool = True,
    ) -> np.ndarray:
        """Return a BGR image with predicted defects highlighted in red."""

        bgr = load_image(image)

        if mask is None:
            mask = self.predict(bgr, fruit_mask=fruit_mask)

        if mask is None:
            raise ValueError("Mask is None.")

        mask = np.asarray(mask)

        if mask.ndim != 2:
            raise ValueError(f"Mask must be 2D. Got shape {mask.shape}.")

        if mask.shape != bgr.shape[:2]:
            raise ValueError(
                "Mask and image dimensions must match. "
                f"Mask {mask.shape}, image {bgr.shape[:2]}."
            )

        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"alpha must be in [0, 1]. Got {alpha}.")

        binary = (mask > 0).astype(np.uint8) * 255
        overlay = bgr.copy()
        defect_pixels = binary > 0

        if np.any(defect_pixels):
            red_layer = np.zeros_like(bgr)
            red_layer[:, :, 2] = 255

            overlay[defect_pixels] = cv2.addWeighted(
                bgr[defect_pixels],
                1.0 - float(alpha),
                red_layer[defect_pixels],
                float(alpha),
                0,
            )

        if draw_contour:
            contours, _ = cv2.findContours(
                binary,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            if contours:
                cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)

        return overlay

    def __repr__(self) -> str:
        return (
            f"TomatoDefectDetector(device='{self.device}', "
            f"image_size={self.image_size}, threshold={self.threshold}, "
            f"min_area={self.min_area})"
        )
