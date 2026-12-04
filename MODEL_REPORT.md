# Model Extraction and Verification Report

Date: 2026-12-04

This report documents how the two trained tomato U-Net models were extracted
from the original AuraInspectAI project, what was copied or adapted, how they
were verified, and what remains unverified.

No original AuraInspectAI files were modified or deleted during the extraction.
The original repository was only read, and its checkpoint bytes were copied.

---

## 1. Selected checkpoints

### 1.1 Tomato segmentation

| Item | Value |
|---|---|
| Source path | `archive/unused_fruit_models/fruit_unet_tomato_yolo_20261020_112725_epoch30.pth` |
| Destination | `segmentation/model/tomato_segmentation.pth` |
| Size | 57,421,651 bytes (54.76 MiB) |
| SHA-256 | `78AB3C4DA27B9385982205CDD43E65372608D7B52CE35587F71A92F7619CA9D4` |
| Epoch | 30 |
| Validation loss | 0.31338161115462965 |
| Validation Dice | 0.9049811913416936 |
| Validation IoU | 0.8307720927091745 |
| Dataset metadata | `tomatods segmentation YOLO polygons` |

Reason for selection: it has the best recorded validation metrics of the
tomato-YOLO segmentation run and is the checkpoint used by the original
tomato evaluation scripts. The `models/` directory no longer contains this
file; the archived copy is the available checkpoint.

The destination SHA-256 was verified identical to the source.

### 1.2 Tomato defect detection

| Item | Value |
|---|---|
| Source path | `models/defect_unet_best_20261008_174717.pth` |
| Destination | `defect_detection/model/tomato_defect_unet.pth` |
| Size | 57,426,735 bytes (54.77 MiB) |
| SHA-256 | `91E97F10C909E18B86E20757D23CD9CC42A70DBAF32FE02696AC4777B0D111EC` |
| Best validation loss | 0.4375136467543515 |

Reason for selection: it is the checkpoint wired into the original
`vision/defect.py` and has the lowest recorded validation loss of the three
available defect checkpoints:

| Checkpoint | Recorded best validation loss |
|---|---|
| `defect_unet_best_20261008_174717.pth` | 0.4375136467543515 |
| `defect_unet_best_20261008_121607.pth` | 0.86267 |
| `archive_fruit_unet_20261020/defect_unet_best_20261008_094736.pth` | 1.27604 |

The destination SHA-256 was verified identical to the source.

### 1.3 Size / Git LFS check

Both checkpoints are about 54.8 MiB, below GitHub's 100 MB regular-file limit.
Git LFS is therefore not required. No file in the repository exceeds 100 MB.

---

## 2. Architecture

Both checkpoints use `segmentation-models-pytorch`'s standard U-Net with a
ResNet-18 encoder:

```python
smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None,
)
```

- 14,328,209 parameters, 182 state-dict entries.
- One output logit channel; `sigmoid` is applied at inference.
- Both state dicts load with `strict=True` with zero missing or unexpected
  keys.
- The models are architecturally identical but trained independently and are
  not interchangeable: each has its own preprocessing contract.

The original project contains no custom model class. Rebuilding the same
`smp.Unet` configuration is the faithful way to restore the networks.

---

## 3. Copied vs adapted

### Copied byte-for-byte

- Both checkpoint files listed above.

### Adapted from original source

| New file | Original reference | What was preserved |
|---|---|---|
| `segmentation/src/model.py` | `training/test_tomato_fruit_unet.py`, `training/train_tomato_fruit_unet.py` | Architecture, `encoder_weights=None`, checkpoint key layout, image size 256 |
| `segmentation/src/preprocessing.py` | `training/test_tomato_fruit_unet.py` | BGR→RGB, `INTER_LINEAR` resize to 256, `/255`, ImageNet mean/std, CHW |
| `segmentation/src/inference.py` | `training/test_tomato_fruit_unet.py` | Sigmoid, probability resize to original size, threshold 0.5, `uint8 {0,255}` |
| `defect_detection/src/model.py` | `vision/defect.py`, `training/train_unet.py` | Architecture, checkpoint key layout, image size 256 |
| `defect_detection/src/preprocessing.py` | `vision/defect.py` | BGR→RGB, `INTER_AREA` resize to 256, `/255` only, CHW |
| `defect_detection/src/inference.py` | `vision/defect.py` | Sigmoid, probability resize, threshold 0.5, fruit-mask restriction, 3×3 open/close, connected components ≥ 35 px, final fruit-mask restriction |

### Not copied

- `vision/segmentation.py`, which uses rembg/ISNet rather than the trained
  segmentation U-Net. It was deliberately not used for tomato segmentation.
- Streamlit UI, routing, quality checks, measurement, configuration and
  training loops.
- Training and evaluation datasets.
- Any original import or hard-coded original path.

### Added

- Validation, device selection, file/Pillow/NumPy input handling, optional
  probability maps, visualisation overlays, defect percentage helper.
- Tests that use synthetic images and require no dataset.
- An end-to-end example script.

---

## 4. Inference contracts preserved

### Segmentation

```text
BGR image
  -> RGB
  -> resize 256×256, INTER_LINEAR
  -> float32 / 255
  -> ImageNet mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]
  -> CHW, batch 1
  -> U-Net -> sigmoid
  -> resize probability map to original (W, H), INTER_LINEAR
  -> threshold >= 0.5
  -> uint8 {0, 255}
```

### Defect detection

```text
BGR image
  -> RGB
  -> resize 256×256, INTER_AREA
  -> float32 / 255 (no mean/std)
  -> CHW, batch 1
  -> U-Net -> sigmoid
  -> resize probability map to original (W, H), INTER_LINEAR
  -> threshold >= 0.5
  -> AND fruit mask
  -> 3×3 elliptical open, then close
  -> connected components, drop area < 35 px
  -> AND fruit mask
  -> uint8 {0, 255}
```

The original defect pipeline always received a fruit mask from segmentation.
The standalone detector accepts an optional `fruit_mask`; when it is `None`,
the whole image is treated as fruit. Passing the segmentation output
reproduces the original integrated behaviour. An empty fruit mask returns an
all-zero mask without running the network, as in the original code.

Both models return masks with the same height and width as the input image.

---

## 5. Dependency environment used for verification

| Package | Verified version |
|---|---|
| Python | 3.13.16 |
| torch | 2.14.1+cpu |
| torchvision | 0.29.1+cpu |
| segmentation-models-pytorch | 0.5.0 |
| opencv-python | 5.0.0 |
| numpy | 2.5.3 |
| Pillow | 12.3.0 |
| pytest | 9.2.0 |
| timm (transitive) | 1.0.30 |

`requirements.txt` pins `segmentation-models-pytorch==0.5.0` to keep the
state-dict layout stable. It allows `pytest>=8,<10`, matching the version used.

---

## 6. Verification performed

### 6.1 Automated tests

Command, from the repository root:

```bash
python -m pytest -q
```

Result:

```text
25 passed, 1 skipped in 50.36s
```

The skip is `test_cuda_loading_and_inference` because `torch.cuda.is_available()`
is `False` in the verification environment. It is not a failure and no test
result was suppressed.

Coverage includes:

- Package-level exports of both public classes.
- Checkpoint existence, size, strict state-dict loading and metadata.
- Parameter/state-dict count and shape equality.
- Preprocessing tensor shape, dtype and normalisation equations.
- NumPy and file-path inference for both models.
- Mask shape, dtype and `{0, 255}` value set.
- CPU device verification.
- Missing file, unreadable file, `None` and empty-array error handling.
- Fruit-mask restriction, mismatched-mask rejection, empty-mask short-circuit.
- Defect percentage calculation.
- Visualisation output shape and pixel changes.
- A subprocess run from a different working directory with only this
  repository on `PYTHONPATH`, asserting that `vision`, `core` and `training`
  are not imported.
- A static scan of package source for original-project imports and paths.

### 6.2 Real-image equivalence against the original logic

The original inference functions were reproduced verbatim in a temporary
read-only validation script (not committed) and run with the same checkpoints.
The standalone predictions were compared pixel-for-pixel.

Segmentation, 10 real images from the original project's
`data/test_tomatoes/` and `data/day4_segmentation/input/`:

```text
10/10 masks exactly equal (np.array_equal == True)
```

Defect detection, 12 real images from
`data/defect_dataset/split/test/images/` with their matching masks:

```text
12/12 masks exactly equal (np.array_equal == True)
```

For the defect comparison, the dataset masks were supplied as the fruit mask
(input restriction), matching the original function's required argument. This
is an equivalence check of the inference code, not an accuracy measurement of
the model. The dataset masks are defect annotations, so the resulting defect
areas are not meaningful as model quality metrics.

Empty-mask behaviour was also checked: both implementations return an
all-zero mask.

### 6.3 Example script

```bash
python examples/run_inference.py "path/to/T0119_S1.png"
```

Completed on CPU and wrote the fruit mask, defect mask, and both overlays.
This is a pipeline smoke test, not an accuracy claim.

### 6.4 CPU / GPU

- CPU: both models loaded and ran successfully. On a 480×640 image, after
  warm-up, each model took about 199 ms per forward pass on the verification
  machine.
- GPU: `torch.cuda.is_available()` was `False`, so no CUDA hardware test was
  possible. The code moves the model and input tensor to the selected device;
  `device="cuda"` raises a clear `RuntimeError` when CUDA is unavailable, and
  `device="auto"` falls back to CPU. The CUDA test exists in the suite and is
  skipped automatically on machines without CUDA.
- GPU execution is therefore implemented but **not hardware-verified** in this
  environment.

---

## 7. Existing metrics (not newly measured)

These values come from the original checkpoints and result files. They are
reported for provenance only; no new accuracy, IoU or Dice evaluation was run
against the original datasets.

### Segmentation checkpoint metadata

- `val_loss`: 0.31338161115462965
- `val_dice`: 0.9049811913416936
- `val_iou`: 0.8307720927091745

### Original segmentation test CSV

`results/tomato_test_evaluation/test_metrics.csv` in the original project has
28 per-image rows. Its summary:

- Mean Dice: 0.8884607142857143
- Mean IoU: 0.8146000000000001
- Minimum Dice: 0.4594
- Maximum Dice: 0.9904

These are the original project's recorded test results for the selected
checkpoint. They were not recomputed here.

### Defect detection

The selected defect checkpoint records only `best_val_loss` =
0.4375136467543515. No defect Dice/IoU metrics or test-metrics CSV were found
in the original project, so none are reported or invented.

---

## 8. Known limitations

- Both models are tomato-specific and were not validated on other crops.
- The defect model produces a binary visible-defect mask; it does not classify
  defect type, severity or cause.
- Without a fruit mask, the standalone defect detector treats the whole image
  as fruit and may retain background predictions. Use the segmentation mask
  for the original integrated behaviour.
- Images are resized to 256×256 for inference; very small or very large inputs
  may lose detail. The probability map is resized back to the original size
  before thresholding, matching the original implementation.
- The training datasets and original evaluation images are not included.
- CUDA execution was not hardware-verified because no CUDA device was
  available.
- The archived segmentation checkpoint is the available copy; the original
  `models/` path referenced by one old script no longer exists.
- The models were trained by the original project; this repository only
  packages inference.

---

## 9. GitHub readiness

- Both checkpoints are under 100 MB, so no Git LFS configuration is required.
- `.gitignore` excludes virtual environments, caches, logs, generated outputs
  and editor files, but intentionally keeps the `.pth` files.
- No API keys, tokens, passwords or private paths were found in repository
  files.
- Tests do not depend on the original project or its datasets.
- A static test enforces that package source does not import or hard-code the
  original project.
- No data files or original-project files were copied.

The repository was initialised with Git and an initial commit was created
locally. It has no remote configured and was **not pushed**.

### Push commands (run only after explicit approval)

Create an empty GitHub repository first, then from the repository root:

```bash
git remote add origin https://github.com/<your-account>/AuraInspect-Tomato-Models.git
git branch -M main
git push -u origin main
```

Or with the GitHub CLI:

```bash
gh repo create AuraInspect-Tomato-Models --public --source=. --remote=origin --push
```

Use `--private` instead of `--public` if the models should not be public.
