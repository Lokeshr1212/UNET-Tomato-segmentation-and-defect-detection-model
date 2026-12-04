"""Tests for the standalone tomato defect detection model."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch


def test_preprocessing_matches_training_contract(
    synthetic_bgr_image: np.ndarray,
) -> None:
    from defect_detection.src.preprocessing import preprocess_image

    tensor = preprocess_image(synthetic_bgr_image)

    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()

    # The defect model uses plain /255 scaling.  It does NOT use ImageNet
    # mean/std normalisation.
    constant_bgr = np.full((64, 64, 3), (100, 150, 200), dtype=np.uint8)
    constant_tensor = preprocess_image(constant_bgr)

    rgb = cv2.cvtColor(constant_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    actual = constant_tensor[0, :, 0, 0].numpy()

    np.testing.assert_allclose(actual, rgb[0, 0], rtol=1e-6, atol=1e-6)


def test_predict_numpy_image(
    defect_model,
    synthetic_bgr_image: np.ndarray,
) -> None:
    mask, probabilities = defect_model.predict(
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


def test_predict_respects_fruit_mask(
    defect_model,
    synthetic_bgr_image: np.ndarray,
) -> None:
    fruit_mask = np.zeros(synthetic_bgr_image.shape[:2], dtype=np.uint8)
    cv2.ellipse(fruit_mask, (320, 235), (170, 160), 0, 0, 360, 255, thickness=-1)

    mask = defect_model.predict(synthetic_bgr_image, fruit_mask=fruit_mask)

    assert mask.shape == synthetic_bgr_image.shape[:2]
    assert np.count_nonzero(mask[fruit_mask == 0]) == 0


def test_empty_fruit_mask_returns_empty_prediction(
    defect_model,
    synthetic_bgr_image: np.ndarray,
) -> None:
    fruit_mask = np.zeros(synthetic_bgr_image.shape[:2], dtype=np.uint8)

    mask, probabilities = defect_model.predict(
        synthetic_bgr_image,
        fruit_mask=fruit_mask,
        return_probabilities=True,
    )

    assert mask.shape == synthetic_bgr_image.shape[:2]
    assert np.count_nonzero(mask) == 0
    assert np.count_nonzero(probabilities) == 0


def test_predict_from_file(
    defect_model,
    synthetic_bgr_image: np.ndarray,
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "defect sample.png"
    assert cv2.imwrite(str(image_path), synthetic_bgr_image)

    mask = defect_model.predict(image_path)

    assert mask.shape == synthetic_bgr_image.shape[:2]
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})


def test_calculate_defect_percentage() -> None:
    from defect_detection.src.inference import calculate_defect_pct

    fruit = np.zeros((10, 10), dtype=np.uint8)
    fruit[2:8, 2:8] = 255

    defects = np.zeros((10, 10), dtype=np.uint8)
    defects[2:5, 2:5] = 255

    assert calculate_defect_pct(fruit, defects) == pytest.approx(25.0)
    assert calculate_defect_pct(fruit, np.zeros_like(fruit)) == 0.0


def test_visualize(defect_model, synthetic_bgr_image: np.ndarray) -> None:
    mask = np.zeros(synthetic_bgr_image.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (320, 235), 60, 255, thickness=-1)

    overlay = defect_model.visualize(synthetic_bgr_image, mask=mask)

    assert overlay.shape == synthetic_bgr_image.shape
    assert overlay.dtype == np.uint8
    assert np.any(overlay[mask > 0] != synthetic_bgr_image[mask > 0])


def test_cpu_inference(defect_model) -> None:
    assert defect_model.device.type == "cpu"


def test_invalid_images_raise_clear_errors(
    defect_model,
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.jpg"

    with pytest.raises(FileNotFoundError):
        defect_model.predict(missing)

    invalid = tmp_path / "not_an_image.jpg"
    invalid.write_text("this is not an image", encoding="utf-8")

    with pytest.raises(ValueError):
        defect_model.predict(invalid)

    with pytest.raises(ValueError):
        defect_model.predict(None)

    with pytest.raises(ValueError):
        defect_model.predict(np.zeros((0, 0, 3), dtype=np.uint8))


def test_mismatched_fruit_mask_raises(
    defect_model,
    synthetic_bgr_image: np.ndarray,
) -> None:
    wrong_shape = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError):
        defect_model.predict(synthetic_bgr_image, fruit_mask=wrong_shape)


def test_device_resolution() -> None:
    from defect_detection.src.inference import resolve_device

    assert resolve_device("auto").type in {"cpu", "cuda"}
    assert resolve_device("cpu").type == "cpu"

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device("cuda")
