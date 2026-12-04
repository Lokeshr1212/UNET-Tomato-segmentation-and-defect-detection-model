# AuraInspect Tomato Models

Standalone inference repository for two trained tomato U-Net models extracted
from the AuraInspectAI project:

1. **Tomato segmentation** — predicts the tomato/fruit region.
2. **Tomato defect detection** — predicts visible defects on a tomato.

Both models are complete, independent inference packages.  They do not import
anything from the original AuraInspectAI project, do not require its
configuration, and do not require the training datasets.

---

## 1. Project overview

The original AuraInspectAI application combines fruit segmentation, physical
measurement, defect detection, grading and routing.  This repository contains
only the two trained neural networks and the code needed to run them:

- The original trained weights, copied byte-for-byte.
- The original U-Net architecture, rebuilt with
  `segmentation-models-pytorch`.
- The original preprocessing, thresholding, resizing and postprocessing.
- A small Python inference API for each model.
- Automated tests that do not require the original project or datasets.

No model was retrained and no checkpoint weights were modified.

---

## 2. Model descriptions

### 2.1 Tomato segmentation U-Net

| Item | Value |
|---|---|
| Task | Binary tomato/fruit segmentation |
| Architecture | U-Net, ResNet-18 encoder |
| Library | `segmentation-models-pytorch` 0.5.0 |
| Input | BGR image, resized to 256 × 256 |
| Normalisation | ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` |
| Output | `uint8` mask, shape `(H, W)`, values `{0, 255}` |
| Threshold | 0.5 on sigmoid probability |
| Checkpoint | `segmentation/model/tomato_segmentation.pth` |

The output is resized back to the original image dimensions before
thresholding, exactly as in the original tomato evaluation code.

### 2.2 Tomato defect detection U-Net

| Item | Value |
|---|---|
| Task | Binary visible-defect segmentation |
| Architecture | U-Net, ResNet-18 encoder |
| Library | `segmentation-models-pytorch` 0.5.0 |
| Input | BGR image, resized to 256 × 256 |
| Normalisation | Plain `float32 / 255.0` (no ImageNet mean/std) |
| Output | `uint8` mask, shape `(H, W)`, values `{0, 255}` |
| Threshold | 0.5 on sigmoid probability |
| Minimum component area | 35 pixels |
| Checkpoint | `defect_detection/model/tomato_defect_unet.pth` |

The original application supplied a fruit mask from the segmentation stage.
`TomatoDefectDetector.predict` accepts an optional `fruit_mask`; when omitted,
the whole image is treated as fruit so the model can run independently.  Pass
the segmentation mask to reproduce the original integrated behaviour.

---

## 3. U-Net architecture

Both checkpoints use the same base architecture:

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None,
)
```

- Encoder: ResNet-18, randomly initialised during training (`encoder_weights=None`).
- Decoder: standard `smp.Unet` decoder with skip connections.
- Output: one logit channel; sigmoid is applied during inference.
- Checkpoint state dicts contain 182 entries and load with `strict=True`.

The two models are architecturally identical but were trained independently
with different data, losses and preprocessing.  They must not be swapped.

---

## 4. Repository structure

```text
AuraInspect-Tomato-Models/
├── segmentation/
│   ├── model/
│   │   └── tomato_segmentation.pth
│   ├── src/
│   │   ├── __init__.py
│   │   ├── model.py
│   │   ├── inference.py
│   │   └── preprocessing.py
│   ├── __init__.py
│   └── README.md
├── defect_detection/
│   ├── model/
│   │   └── tomato_defect_unet.pth
│   ├── src/
│   │   ├── __init__.py
│   │   ├── model.py
│   │   ├── inference.py
│   │   └── preprocessing.py
│   ├── __init__.py
│   └── README.md
├── examples/
│   └── README.md
├── tests/
│   ├── conftest.py
│   ├── test_model_loading.py
│   ├── test_segmentation.py
│   └── test_defect_detection.py
├── requirements.txt
├── .gitignore
├── README.md
└── MODEL_REPORT.md
```

---

## 5. Installation

Python 3.10–3.13 is supported.  The repository was verified with Python 3.13.

```bash
cd AuraInspect-Tomato-Models

python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

If you need CUDA, install the PyTorch build that matches your CUDA version
first, following <https://pytorch.org/get-started/locally/>, then install the
remaining requirements:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

`requirements.txt` pins `segmentation-models-pytorch==0.5.0` because that is the
version used to train and verify the checkpoints.

---

## 6. CPU inference

CPU inference works out of the box.  `device="auto"` (the default) selects CPU
when CUDA is unavailable.

```python
from segmentation.src.inference import TomatoSegmenter

model = TomatoSegmenter(device="cpu")
mask = model.predict("path/to/tomato.jpg")
```

Run Python from the repository root so that the `segmentation` and
`defect_detection` packages are importable.

---

## 7. GPU inference

Use `device="cuda"` to place the model and input tensor on the GPU:

```python
from segmentation.src.inference import TomatoSegmenter

model = TomatoSegmenter(device="cuda")
mask = model.predict("path/to/tomato.jpg")
```

If CUDA is not available, an explicit `device="cuda"` request raises a clear
`RuntimeError`.  `device="auto"` is the safe portable choice.  The verification
environment used for this repository had no CUDA device; the CUDA code path is
implemented but not hardware-verified there.  See `MODEL_REPORT.md`.

---

## 8. Example Python usage

### Segmentation

```python
from segmentation.src.inference import TomatoSegmenter

segmenter = TomatoSegmenter()  # CPU or CUDA automatically

mask = segmenter.predict("tomato.jpg")
print(mask.shape, mask.dtype)          # (H, W) uint8
print(sorted(set(mask.ravel().tolist())))  # [0, 255]

mask, probabilities = segmenter.predict(
    "tomato.jpg",
    return_probabilities=True,
)
```

### Defect detection

```python
from defect_detection.src.inference import TomatoDefectDetector

detector = TomatoDefectDetector()

defect_mask = detector.predict("tomato.jpg")
mask, probabilities = detector.predict(
    "tomato.jpg",
    return_probabilities=True,
)
```

### Combined pipeline

```python
from segmentation.src.inference import TomatoSegmenter
from defect_detection.src.inference import TomatoDefectDetector

segmenter = TomatoSegmenter()
detector = TomatoDefectDetector()

fruit_mask = segmenter.predict("tomato.jpg")
defect_mask = detector.predict("tomato.jpg", fruit_mask=fruit_mask)
defect_pct = detector.defect_percentage(fruit_mask, defect_mask)

print(f"Defect area: {defect_pct:.2f}% of fruit")
```

### Saving visualisations

```python
import cv2

overlay = segmenter.visualize("tomato.jpg", mask=fruit_mask)
cv2.imwrite("segmentation_overlay.png", overlay)

defect_overlay = detector.visualize("tomato.jpg", mask=defect_mask)
cv2.imwrite("defect_overlay.png", defect_overlay)
```

### NumPy input

Both models accept a NumPy BGR image directly:

```python
import cv2

image = cv2.imread("tomato.jpg")   # BGR uint8, shape (H, W, 3)
mask = segmenter.predict(image)
```

---

## 9. Expected input and output formats

### Input

Accepted by both interfaces:

- `str` or `pathlib.Path` to an image file.
- Pillow `Image.Image`.
- NumPy array:
  - 2D grayscale, or
  - 3D BGR / BGRA / RGB-like image, or
  - `uint8`, or floating point in `[0, 1]` / `[0, 255]`.

NumPy inputs are interpreted as **BGR**, matching OpenCV and the original
training code.  Images are converted to RGB internally.

### Output

- `mask`: `numpy.ndarray`, `uint8`, shape `(H, W)`, values `{0, 255}`.
  - Segmentation: `255` = tomato.
  - Defect detection: `255` = visible defect.
- Optional probability map from `return_probabilities=True`:
  `numpy.ndarray`, `float32`, shape `(H, W)`, values in `[0, 1]`.
- `visualize(...)`: BGR `uint8` image with the mask highlighted.

For defect detection, an optional `fruit_mask` can be supplied as a 2D binary
`uint8` array with the same `(H, W)` as the image.  Defect pixels are always
restricted to that mask.

---

## 10. Running the tests

From the repository root:

```bash
pytest -q
```

The test suite covers:

- Checkpoint existence and strict architecture loading.
- Checkpoint metadata and state-dict shape matching.
- Preprocessing shape, dtype and normalisation behaviour.
- Inference from NumPy input and from an image file.
- Output mask dimensions, dtype and valid values.
- CPU inference for both models.
- Invalid-image handling.
- Fruit-mask restriction and defect-percentage calculation.
- A subprocess test that runs both interfaces from a different working
  directory with only this repository on `PYTHONPATH`.
- A static check that the package source does not import or hard-code the
  original AuraInspectAI project.

Tests use synthetic images so they do not depend on the original dataset.
Real-image validation was performed separately and is documented in
`MODEL_REPORT.md`.

---

## 11. Known limitations

- The models are trained for tomatoes only.  They are not validated for other
  crops.
- The defect model detects visible defects as a binary mask.  It does not
  classify defect types.
- The original defect pipeline used a fruit mask from segmentation.  When
  `fruit_mask` is omitted, the detector treats the whole image as fruit and may
  retain predictions in background regions.
- The checkpoints were trained at 256 × 256.  Very small or very large images
  are resized to that resolution before inference and the probability map is
  resized back.
- The training datasets are not included in this repository.
- Existing evaluation numbers from the original AuraInspectAI project are
  reported in `MODEL_REPORT.md` only where they already existed.  No new
  accuracy, IoU, Dice or defect-detection metrics were fabricated.
- The verification environment had no CUDA device, so GPU execution is
  implemented but was not hardware-tested here.
- Both checkpoint files are about 55 MB, below GitHub's 100 MB regular-file
  limit.  Git LFS is not required.

---

## Licence and provenance

The weights and architecture were extracted from the existing AuraInspectAI
project.  Refer to that project's terms for dataset and model provenance.
