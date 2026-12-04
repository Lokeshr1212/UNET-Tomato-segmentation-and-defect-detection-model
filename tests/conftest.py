"""Shared pytest fixtures for the standalone tomato model repository."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]

# Make ``segmentation`` and ``defect_detection`` importable when pytest is
# invoked from any working directory.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def synthetic_bgr_image() -> np.ndarray:
    """Deterministic synthetic tomato-like BGR image for smoke tests.

    These tests deliberately do not require the original dataset.  Real-image
    validation was performed separately and is documented in MODEL_REPORT.md.
    """

    height, width = 480, 640

    image = np.zeros((height, width, 3), dtype=np.uint8)

    # Simple background gradient.
    for y in range(height):
        value = int(25 + 40 * y / max(height - 1, 1))
        image[y, :, :] = (value, value + 5, value)

    # Green leaf/stem area and a red-orange tomato.
    cv2.rectangle(image, (0, 360), (639, 479), (30, 90, 30), thickness=-1)
    cv2.circle(image, (320, 235), 155, (40, 70, 210), thickness=-1)
    cv2.circle(image, (270, 190), 35, (60, 60, 230), thickness=-1)
    cv2.circle(image, (375, 285), 24, (35, 35, 175), thickness=-1)

    # A little deterministic texture.
    rng = np.random.default_rng(20261008)
    noise = rng.integers(-8, 9, size=image.shape, dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return image


@pytest.fixture(scope="session")
def segmentation_model():
    from segmentation.src.inference import TomatoSegmenter

    return TomatoSegmenter(device="cpu")


@pytest.fixture(scope="session")
def defect_model():
    from defect_detection.src.inference import TomatoDefectDetector

    return TomatoDefectDetector(device="cpu")
