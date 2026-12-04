# Tomato Segmentation U-Net

Binary tomato/fruit segmentation model extracted from AuraInspectAI.

## Checkpoint

`model/tomato_segmentation.pth`

The checkpoint was selected from the original project:

```text
archive/unused_fruit_models/fruit_unet_tomato_yolo_20261020_112725_epoch30.pth
```

It is an epoch-30 checkpoint from the tomato segmentation YOLO-polygon run
`20261020_112725`.  The checkpoint metadata records:

| Key | Value |
|---|---|
| `encoder_name` | `resnet18` |
| `input_channels` | `3` |
| `classes` | `1` |
| `image_size` | `256` |
| `epoch` | `30` |
| `val_loss` | `0.31338161115462965` |
| `val_dice` | `0.9049811913416936` |
| `val_iou` | `0.8307720927091745` |
| `dataset` | `tomatods segmentation YOLO polygons` |

These are checkpoint metadata values from the original training run, not new
measurements.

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

## Input preprocessing

The exact original inference contract is preserved:

1. Load image as BGR uint8.
2. Convert BGR → RGB.
3. Resize to `256 × 256` with `cv2.INTER_LINEAR`.
4. Convert to `float32` and divide by `255.0`.
5. Normalise with ImageNet statistics:
   - mean `[0.485, 0.456, 0.406]`
   - std `[0.229, 0.224, 0.225]`
6. Convert HWC → CHW and add a batch dimension.

## Output postprocessing

1. Run the U-Net and apply `sigmoid`.
2. Resize the probability map to the original image size with
   `cv2.INTER_LINEAR`.
3. Threshold at `0.5`.
4. Convert to `uint8` values `{0, 255}`.

The mask has the same height and width as the input image.

## Python usage

Run from the repository root.

```python
from segmentation.src.inference import TomatoSegmenter

segmenter = TomatoSegmenter()          # auto CPU/CUDA
mask = segmenter.predict("tomato.jpg") # (H, W) uint8, {0, 255}

mask, probabilities = segmenter.predict(
    "tomato.jpg",
    return_probabilities=True,
)

overlay = segmenter.visualize("tomato.jpg", mask=mask)
```

Explicit devices:

```python
cpu_model = TomatoSegmenter(device="cpu")
gpu_model = TomatoSegmenter(device="cuda")  # raises if CUDA is unavailable
```

NumPy input:

```python
import cv2

image = cv2.imread("tomato.jpg")   # BGR uint8
mask = segmenter.predict(image)
```

## API

### `TomatoSegmenter(...)`

| Argument | Default | Description |
|---|---|---|
| `checkpoint_path` | bundled checkpoint | Alternative checkpoint path |
| `device` | `None` / auto | `"cpu"`, `"cuda"`, `"auto"` or `torch.device` |
| `image_size` | checkpoint metadata (`256`) | Network input size |
| `threshold` | `0.5` | Sigmoid threshold |

### `predict(image, return_probabilities=False)`

Returns a `uint8` mask with values `{0, 255}` and shape `(H, W)`.  When
`return_probabilities=True`, returns `(mask, probabilities)` where
`probabilities` is a `float32` array in `[0, 1]`.

### `predict_probabilities(image)`

Returns only the resized `float32` probability map.

### `visualize(image, mask=None, alpha=0.45, draw_contour=True)`

Returns a BGR `uint8` image with the tomato region highlighted in green.  If
`mask` is omitted, inference is run first.

## Files

```text
segmentation/
├── model/
│   └── tomato_segmentation.pth
├── src/
│   ├── model.py          # architecture + checkpoint loading
│   ├── inference.py      # TomatoSegmenter API
│   └── preprocessing.py  # load, resize, normalise, threshold helpers
└── README.md
```

## Notes

- The model is trained for tomatoes only.
- The model was not retrained or modified for this repository.
- The original test-metrics CSV from the source project is referenced in the
  root `MODEL_REPORT.md`; the dataset itself is not included here.
