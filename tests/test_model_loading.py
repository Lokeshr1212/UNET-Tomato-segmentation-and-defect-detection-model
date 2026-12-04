"""Checkpoint, architecture and independence tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def test_segmentation_checkpoint_exists(repo_root: Path) -> None:
    checkpoint = repo_root / "segmentation" / "model" / "tomato_segmentation.pth"
    assert checkpoint.is_file(), f"Missing checkpoint: {checkpoint}"
    assert checkpoint.stat().st_size > 1_000_000


def test_defect_checkpoint_exists(repo_root: Path) -> None:
    checkpoint = repo_root / "defect_detection" / "model" / "tomato_defect_unet.pth"
    assert checkpoint.is_file(), f"Missing checkpoint: {checkpoint}"
    assert checkpoint.stat().st_size > 1_000_000


def test_package_level_exports() -> None:
    from defect_detection import TomatoDefectDetector
    from defect_detection.src.inference import (
        TomatoDefectDetector as SourceDefectDetector,
    )
    from segmentation import TomatoSegmenter
    from segmentation.src.inference import (
        TomatoSegmenter as SourceSegmenter,
    )

    assert TomatoSegmenter is SourceSegmenter
    assert TomatoDefectDetector is SourceDefectDetector


def test_segmentation_architecture_matches_checkpoint() -> None:
    from segmentation.src.model import build_model, load_checkpoint

    state_dict, metadata = load_checkpoint(map_location="cpu")
    model = build_model()

    result = model.load_state_dict(state_dict, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert len(state_dict) == len(model.state_dict())

    for key, tensor in model.state_dict().items():
        assert key in state_dict
        assert tuple(state_dict[key].shape) == tuple(tensor.shape)

    assert metadata["encoder_name"] == "resnet18"
    assert int(metadata["input_channels"]) == 3
    assert int(metadata["classes"]) == 1
    assert int(metadata["image_size"]) == 256


def test_defect_architecture_matches_checkpoint() -> None:
    from defect_detection.src.model import build_model, load_checkpoint

    state_dict, metadata = load_checkpoint(map_location="cpu")
    model = build_model()

    result = model.load_state_dict(state_dict, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert len(state_dict) == len(model.state_dict())

    for key, tensor in model.state_dict().items():
        assert key in state_dict
        assert tuple(state_dict[key].shape) == tuple(tensor.shape)

    assert metadata["encoder_name"] == "resnet18"
    assert int(metadata["image_size"]) == 256
    assert model.encoder.conv1.weight.shape[1] == 3
    assert model.segmentation_head[0].out_channels == 1


def test_source_has_no_original_project_imports(repo_root: Path) -> None:
    """Fail if package source imports or hard-codes the original project."""

    forbidden = [
        "c:\\users\\lokes",
        "desktop\\aurainspectai",
        "aurainspectai\\",
        "from vision",
        "import vision",
        "from core",
        "import core",
        "from training",
        "import training",
        "from config",
        "import config",
        "data/fruit_segmentation",
        "data/defect_dataset",
        "config/config.yaml",
    ]

    source_files = sorted(
        path
        for package in ("segmentation", "defect_detection")
        for path in (repo_root / package).rglob("*.py")
    )

    assert source_files, "No package source files found."

    failures = []

    for path in source_files:
        text = path.read_text(encoding="utf-8")
        lower = text.lower()

        for pattern in forbidden:
            if pattern in lower:
                failures.append(f"{path.relative_to(repo_root)} contains {pattern!r}")

    assert not failures, "Original-project dependency found:\n" + "\n".join(failures)


def test_both_interfaces_run_in_isolated_subprocess(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    """Run both models from a different cwd with only this repo on PYTHONPATH."""

    script = r"""
import json
import numpy as np
import sys

from segmentation.src.inference import TomatoSegmenter
from defect_detection.src.inference import TomatoDefectDetector

image = np.zeros((120, 160, 3), dtype=np.uint8)
image[:, :, :] = (20, 60, 20)
image[20:100, 30:130] = (40, 70, 210)

segmenter = TomatoSegmenter(device="cpu")
detector = TomatoDefectDetector(device="cpu")

seg_mask = segmenter.predict(image)
defect_mask = detector.predict(image)

print(json.dumps({
    "segmentation_shape": list(seg_mask.shape),
    "segmentation_dtype": str(seg_mask.dtype),
    "segmentation_values": sorted(int(v) for v in np.unique(seg_mask)),
    "defect_shape": list(defect_mask.shape),
    "defect_dtype": str(defect_mask.dtype),
    "defect_values": sorted(int(v) for v in np.unique(defect_mask)),
    "vision_imported": "vision" in sys.modules,
    "core_imported": "core" in sys.modules,
    "training_imported": "training" in sys.modules,
}))
"""

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert completed.returncode == 0, (
        "Isolated subprocess failed.\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    payload = json.loads(completed.stdout.strip().splitlines()[-1])

    assert payload["segmentation_shape"] == [120, 160]
    assert payload["defect_shape"] == [120, 160]
    assert payload["segmentation_dtype"] == "uint8"
    assert payload["defect_dtype"] == "uint8"
    assert set(payload["segmentation_values"]).issubset({0, 255})
    assert set(payload["defect_values"]).issubset({0, 255})
    assert payload["vision_imported"] is False
    assert payload["core_imported"] is False
    assert payload["training_imported"] is False


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available in this environment.",
)
def test_cuda_loading_and_inference() -> None:
    from segmentation.src.inference import TomatoSegmenter
    from defect_detection.src.inference import TomatoDefectDetector

    import numpy as np

    image = np.zeros((96, 128, 3), dtype=np.uint8)
    image[:, :, 1] = 120

    segmenter = TomatoSegmenter(device="cuda")
    detector = TomatoDefectDetector(device="cuda")

    assert segmenter.device.type == "cuda"
    assert detector.device.type == "cuda"
    assert segmenter.predict(image).shape == (96, 128)
    assert detector.predict(image).shape == (96, 128)
