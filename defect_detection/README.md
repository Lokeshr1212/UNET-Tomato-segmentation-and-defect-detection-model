# Tomato Defect Detection U-Net

Binary visible-defect segmentation model extracted from AuraInspectAI.

## Checkpoint

`model/tomato_defect_unet.pth`

The checkpoint was selected from the original project:

```text
models/defect_unet_best_20261008_174717.pth
```

It is the defect U-Net checkpoint currently referenced by the original
`vision/defect.py` and has the lowest recorded validation loss of the three
available defect checkpoints.  The checkpoint metadata records:

| Key | Value |
|---|---|
| `encoder_name` | `resnet18` |
| `image_size` | `256` |
| `best_val_loss` | `0.4375136467543515` |

The checkpoint has no `classes` or `input_channels` metadata entries; the
original training script and `vision/defect.py` use 3 input channels and 1
output class, which are the values used here.

## Architecture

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

- U-Net with ResNet-18 encoder.
- One output logit channel.
- Sigmoid applied during inference.
- State dict loads with `strict=True`.

This is the same base architecture as the segmentation model, but the two
checkpoints are independent and must not be interchanged.

## Input preprocessing

The exact original defect inference contract is preserved:

1. Load image as BGR uint8.
2. Convert BGR → RGB.
3. Resize to `256 × 256` with `cv2.INTER_AREA`.
4. Convert to `float32` and divide by `255.0`.
5. Convert HWC → CHW and add a batch dimension.

There is **no ImageNet mean/std normalisation** for this model.

## Output postprocessing

1. Run the U-Net and apply `sigmoid`.
2. Resize the probability map to the original image size with
   `cv2.INTER_LINEAR`.
3. Threshold at `0.5`.
4. Restrict to the fruit mask.
5. Apply a 3 × 3 elliptical morphological open, then close.
6. Remove connected components smaller than 35 pixels.
7. Restrict to the fruit mask again.
8. Convert to `uint8` values `{0, 255}`.

The mask has the same height and width as the input image.

## Fruit mask behaviour

The original AuraInspectAI pipeline always passed the segmentation mask into
the defect detector.  This standalone detector makes that mask optional:

- `fruit_mask=None` → the whole image is treated as fruit, so the model can be
  used independently.
- `fruit_mask=<binary mask>` → defect predictions are restricted to the fruit
  exactly as in the original integrated pipeline.

Example with the segmentation model:

```python
from segmentation.src.inference import TomatoSegmenter
from defect_detection.src.inference import TomatoDefectDetector

segmenter = TomatoSegmenter()
detector = TomatoDefectDetector()

fruit_mask = segmenter.predict("tomato.jpg")
defect_mask = detector.predict("tomato.jpg", fruit_mask=fruit_mask)
```

## Python usage

Run from the repository root.

```python
from defect_detection.src.inference import TomatoDefectDetector

detector = TomatoDefectDetector()          # auto CPU/CUDA
mask = detector.predict("tomato.jpg")      # (H, W) uint8, {0, 255}

mask, probabilities = detector.predict(
    "tomato.jpg",
    return_probabilities=True,
)

overlay = detector.visualize("tomato.jpg", mask=mask)
```

Explicit devices:

```python
cpu_model = TomatoDefectDetector(device="cpu")
gpu_model = TomatoDefectDetector(device="cuda")  # raises if CUDA is unavailable
```

NumPy input and fruit mask:

```python
import cv2

image = cv2.imread("tomato.jpg")            # BGR uint8
fruit_mask = cv2.imread("fruit_mask.png", cv2.IMREAD_GRAYSCALE)

mask = detector.predict(image, fruit_mask=fruit_mask)
percentage = detector.defect_percentage(fruit_mask, mask)
```

## API

### `TomatoDefectDetector(...)`

| Argument | Default | Description |
|---|---|---|
| `checkpoint_path` | bundled checkpoint | Alternative checkpoint path |
| `device` | `None` / auto | `"cpu"`, `"cuda"`, `"auto"` or `torch.device` |
| `image_size` | checkpoint metadata (`256`) | Network input size |
| `threshold` | `0.5` | Sigmoid threshold |
| `min_area` | `35` | Minimum connected-component area |

### `predict(image, fruit_mask=None, return_probabilities=False)`

Returns a `uint8` mask with values `{0, 255}` and shape `(H, W)`.  When
`return_probabilities=True`, returns `(mask, probabilities)` where
`probabilities` is a `float32` array in `[0, 1]`.

If the supplied fruit mask contains no foreground pixels, an all-zero mask is
returned without running the network, matching the original behaviour.

### `predict_probabilities(image)`

Returns only the resized `float32` probability map.

### `defect_percentage(fruit_mask, defect_mask)`

Returns the percentage of fruit pixels covered by defects.

### `visualize(image, mask=None, fruit_mask=None, alpha=0.45, draw_contour=True)`

Returns a BGR `uint8` image with predicted defects highlighted in red.  If
`mask` is omitted, inference is run first.

## Files

```text
defect_detection/
├── model/
│   └── tomato_defect_unet.pth
├── src/
│   ├── model.py          # architecture + checkpoint loading
│   ├── inference.py      # TomatoDefectDetector API
│   └── preprocessing.py  # load, resize, /255 preprocessing
└── README.md
```

## Notes

- The model detects visible defects as a binary mask; it does not classify
  defect types.
- The model is trained for tomatoes only.
- The model was not retrained or modified for this repository.
- No defect-detection accuracy, IoU or Dice score is claimed here.  The
  original project did not contain a defect test-metrics CSV, so none was
  invented.
