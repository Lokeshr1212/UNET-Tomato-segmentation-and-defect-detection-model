"""Run both tomato models on an image and save masks/overlays.

Usage
-----
    python examples/run_inference.py path/to/tomato.jpg

If no image path is given, a deterministic synthetic tomato-like image is
generated so the example always runs.  Outputs are written to
``examples/output/`` (ignored by Git).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from defect_detection.src.inference import TomatoDefectDetector  # noqa: E402
from segmentation.src.inference import TomatoSegmenter  # noqa: E402


OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def synthetic_image() -> np.ndarray:
    """Return a deterministic tomato-like BGR image."""

    height, width = 480, 640
    image = np.zeros((height, width, 3), dtype=np.uint8)

    for y in range(height):
        value = int(25 + 40 * y / max(height - 1, 1))
        image[y, :, :] = (value, value + 5, value)

    cv2.rectangle(image, (0, 360), (639, 479), (30, 90, 30), thickness=-1)
    cv2.circle(image, (320, 235), 155, (40, 70, 210), thickness=-1)
    cv2.circle(image, (270, 190), 35, (60, 60, 230), thickness=-1)
    cv2.circle(image, (375, 285), 24, (35, 35, 175), thickness=-1)

    return image


def load_input() -> tuple[np.ndarray, str]:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"Could not read image: {path}")
        return image, path.stem

    return synthetic_image(), "synthetic_tomato"


def main() -> int:
    image, name = load_input()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    segmenter = TomatoSegmenter()
    detector = TomatoDefectDetector()

    fruit_mask = segmenter.predict(image)
    defect_mask = detector.predict(image, fruit_mask=fruit_mask)
    defect_pct = detector.defect_percentage(fruit_mask, defect_mask)

    outputs = {
        f"{name}_fruit_mask.png": fruit_mask,
        f"{name}_defect_mask.png": defect_mask,
        f"{name}_segmentation_overlay.png": segmenter.visualize(
            image,
            mask=fruit_mask,
        ),
        f"{name}_defect_overlay.png": detector.visualize(
            image,
            mask=defect_mask,
        ),
    }

    for filename, output in outputs.items():
        destination = OUTPUT_DIR / filename
        if not cv2.imwrite(str(destination), output):
            raise SystemExit(f"Could not write {destination}")
        print(f"Wrote {destination}")

    print(f"Device: {segmenter.device}")
    print(f"Fruit area: {np.count_nonzero(fruit_mask)} pixels")
    print(f"Defect area: {defect_pct:.2f}% of fruit")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
