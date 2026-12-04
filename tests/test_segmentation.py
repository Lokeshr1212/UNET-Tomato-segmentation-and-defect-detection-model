"""Tests for the standalone tomato segmentation model."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch


def test_preprocessing_matches_training_contract(
    synthetic_bgr_image: np.ndarray,
) -> None:
    from segmentation.src.preprocessing import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        preprocess_image,
    )

    tensor = preprocess_image(synthetic_bgr_image)

    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()

    # Verify normalisation on a constant patch.  Resizing a constant image
    # preserves the constant, so the first pixel is deterministic.
    constant_bgr = np.full((64, 64, 3), (100, 150, 200), dtype=np.uint8)
    constant_tensor = preprocess_image(constant_bgr)

    rgb = cv2.cvtColor(constant_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    expected = ((rgb - IMAGENET_MEAN) / IMAGENET_STD)[0, 0]
    actual = constant_tensor[0, :, 0, 0].numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_predict_numpy_image(
    segmentation_model,
    synthetic_bgr_image: np.ndarray,
) -> None:
    mask, probabilities = segmentation_model.predict(
        synthetic_bgr_image,
        return_probabilities=True,
    )

    height, width = synthetic_bgr_image.shape[:2]

    assert mask.shape == (height, width)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})

    assert probabilities.shape == (height, width)
    assert probabilities.dtype == np.float32
    assert np.isfinite(probabilities).all()
    assert float(probabilities.min()) >= 0.0
    assert float(probabilities.max()) <= 1.0

    # The binary mask must be the thresholded probability map.
    expected = (probabilities >= segmentation_model.threshold).astype(np.uint8) * 255
    np.testing.assert_array_equal(mask, expected)


def test_predict_from_file(
    segmentation_model,
    synthetic_bgr_image: np.ndarray,
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "tomato sample.png"
    assert cv2.imwrite(str(image_path), synthetic_bgr_image)

    mask = segmentation_model.predict(image_path)

    assert mask.shape == synthetic_bgr_image.shape[:2]
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})


def test_visualize(segmentation_model, synthetic_bgr_image: np.ndarray) -> None:
    mask = np.zeros(synthetic_bgr_image.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (320, 235), 80, 255, thickness=-1)

    overlay = segmentation_model.visualize(synthetic_bgr_image, mask=mask)

    assert overlay.shape == synthetic_bgr_image.shape
    assert overlay.dtype == np.uint8
    assert np.any(overlay[mask > 0] != synthetic_bgr_image[mask > 0])


def test_cpu_inference(segmentation_model) -> None:
    assert segmentation_model.device.type == "cpu"


def test_invalid_images_raise_clear_errors(
    segmentation_model,
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.jpg"

    with pytest.raises(FileNotFoundError):
        segmentation_model.predict(missing)

    invalid = tmp_path / "not_an_image.jpg"
    invalid.write_text("this is not an image", encoding="utf-8")

    with pytest.raises(ValueError):
        segmentation_model.predict(invalid)

    with pytest.raises(ValueError):
        segmentation_model.predict(None)

    with pytest.raises(ValueError):
        segmentation_model.predict(np.zeros((0, 0, 3), dtype=np.uint8))


def test_device_resolution() -> None:
    from segmentation.src.inference import resolve_device

    assert resolve_device("auto").type in {"cpu", "cuda"}
    assert resolve_device("cpu").type == "cpu"

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device("cuda")
