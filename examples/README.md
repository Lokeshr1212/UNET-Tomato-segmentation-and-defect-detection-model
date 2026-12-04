# Examples

This folder contains a small end-to-end example that runs both models on the
same image.

## Run with the built-in synthetic image

From the repository root:

```bash
python examples/run_inference.py
```

## Run with your own image

```bash
python examples/run_inference.py path/to/tomato.jpg
```

Outputs are written to `examples/output/` (ignored by Git):

| File | Contents |
|---|---|
| `<name>_fruit_mask.png` | Segmentation mask, `uint8` `{0, 255}` |
| `<name>_defect_mask.png` | Defect mask, `uint8` `{0, 255}` |
| `<name>_segmentation_overlay.png` | Tomato highlighted in green |
| `<name>_defect_overlay.png` | Visible defects highlighted in red |

The console prints the selected device, the fruit pixel count and the defect
percentage of the fruit.

## Combined pipeline in one snippet

```python
import cv2

from segmentation.src.inference import TomatoSegmenter
from defect_detection.src.inference import TomatoDefectDetector

image = cv2.imread("tomato.jpg")  # BGR uint8

segmenter = TomatoSegmenter()
detector = TomatoDefectDetector()

fruit_mask = segmenter.predict(image)
defect_mask = detector.predict(image, fruit_mask=fruit_mask)

print("fruit pixels:", int((fruit_mask > 0).sum()))
print("defect %:", detector.defect_percentage(fruit_mask, defect_mask))
```

## Notes

- Images are read as BGR, matching OpenCV and the original training code.
- Both models accept a file path, a Pillow image or a NumPy array.
- `device=None` selects CUDA when available, otherwise CPU.  Pass
  `device="cpu"` or `device="cuda"` to force a device.
- If the fruit mask is empty, the defect detector returns an all-zero mask
  without running the network, matching the original application.
