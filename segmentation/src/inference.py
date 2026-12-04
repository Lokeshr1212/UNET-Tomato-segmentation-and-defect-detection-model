"""Standalone inference interface for the tomato segmentation U-Net.

Example
-------
>>> from segmentation.src.inference import TomatoSegmenter
>>> model = TomatoSegmenter()
>>> mask = model.predict("tomato.jpg")
>>> mask.shape
(480, 640)
>>> sorted(set(mask.ravel().tolist()))
[0, 255]

The output is a uint8 binary mask (0 = background, 255 = tomato) with the
same height and width as the input image.  The inference pipeline is a
faithful copy of the original AuraInspectAI segmentation evaluation:

    BGR -> RGB -> 256x256 INTER_LINEAR -> /255 -> ImageNet normalisation
        -> U-Net -> sigmoid -> bilinear resize to original size
        -> threshold at 0.5 -> uint8 {0, 255}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
import torch

from .model import DEFAULT_IMAGE_SIZE, DEFAULT_CHECKPOINT_PATH, load_model
from .preprocessing import (
    ImageInput,
    load_image,
    preprocess_image,
    resize_probability_map,
    threshold_probabilities,
)


DEFAULT_THRESHOLD = 0.5


def resolve_device(
    device: Optional[Union[str, torch.device]] = None,
) -> torch.device:
    """Resolve ``None``/``"auto"`` to CUDA when available, else CPU.

    An explicit CUDA request on a machine without CUDA raises a clear error
    rather than silently moving the model somewhere unexpected.
    """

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


class TomatoSegmenter:
    """Load the trained tomato segmentation U-Net and run inference."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        image_size: Optional[int] = None,
        threshold: float = DEFAULT_THRESHOLD,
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

        self.threshold = float(threshold)

    def _predict_array(self, image: np.ndarray) -> np.ndarray:
        """Run the network and return a probability map at original size."""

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
        return_probabilities: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict a binary tomato mask.

        Parameters
        ----------
        image:
            File path, Pillow image or NumPy image (BGR, grayscale or BGRA).
        return_probabilities:
            When True, return ``(mask, probability_map)``.

        Returns
        -------
        numpy.ndarray
            ``uint8`` mask with values 0 and 255 and shape ``(H, W)``.
        """

        bgr = load_image(image)
        probabilities = self._predict_array(bgr)
        mask = threshold_probabilities(probabilities, self.threshold)

        if return_probabilities:
            return mask, probabilities

        return mask

    def visualize(
        self,
        image: ImageInput,
        mask: Optional[np.ndarray] = None,
        alpha: float = 0.45,
        draw_contour: bool = True,
    ) -> np.ndarray:
        """Return a BGR image with the predicted tomato highlighted in green.

        If ``mask`` is omitted, inference is run first.
        """

        bgr = load_image(image)

        if mask is None:
            mask = self.predict(bgr)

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
        foreground = binary > 0

        if np.any(foreground):
            highlight = np.zeros_like(bgr)
            highlight[:, :, 1] = 255

            overlay[foreground] = cv2.addWeighted(
                bgr[foreground],
                1.0 - float(alpha),
                highlight[foreground],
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
                cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

        return overlay

    def __repr__(self) -> str:
        return (
            f"TomatoSegmenter(device='{self.device}', "
            f"image_size={self.image_size}, threshold={self.threshold})"
        )
