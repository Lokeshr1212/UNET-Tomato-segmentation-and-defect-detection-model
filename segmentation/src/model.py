"""U-Net architecture and checkpoint loading for tomato segmentation.

The selected checkpoint was trained with
``segmentation_models_pytorch.Unet`` and a ResNet-18 encoder.  No custom
architecture code exists in the original project, so rebuilding the same
``smp.Unet`` configuration is the faithful way to restore the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import torch
import segmentation_models_pytorch as smp


ENCODER_NAME = "resnet18"
INPUT_CHANNELS = 3
NUM_CLASSES = 1
DEFAULT_IMAGE_SIZE = 256
ACTIVATION = None

# ``model.py`` lives in segmentation/src/, so the checkpoint is in
# segmentation/model/.
DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1]
    / "model"
    / "tomato_segmentation.pth"
)


def build_model(
    encoder_name: str = ENCODER_NAME,
    input_channels: int = INPUT_CHANNELS,
    classes: int = NUM_CLASSES,
    activation: Optional[str] = ACTIVATION,
) -> torch.nn.Module:
    """Build the exact U-Net architecture used for the checkpoint."""

    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=int(input_channels),
        classes=int(classes),
        activation=activation,
    )


def _split_checkpoint(
    checkpoint: Mapping[str, Any],
) -> Tuple[Mapping[str, Any], Dict[str, Any]]:
    """Separate the state dict from checkpoint metadata."""

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        metadata = {
            key: value
            for key, value in checkpoint.items()
            if key != "model_state_dict"
        }
    else:
        # Some early checkpoints were saved as a bare state dict.
        state_dict = checkpoint
        metadata = {}

    if not isinstance(state_dict, Mapping):
        raise ValueError(
            "Checkpoint does not contain a valid state dict. "
            f"Got {type(state_dict).__name__}."
        )

    return state_dict, metadata


def load_checkpoint(
    checkpoint_path: Optional[Union[str, Path]] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[Mapping[str, Any], Dict[str, Any]]:
    """Load a checkpoint safely and return ``(state_dict, metadata)``.

    ``weights_only=True`` is used where supported so that checkpoint loading
    cannot execute arbitrary pickle code.  All metadata in the selected
    checkpoint consists of plain Python values and tensors.
    """

    path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT_PATH

    if not path.is_file():
        raise FileNotFoundError(f"Segmentation checkpoint not found: {path}")

    try:
        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )
    except TypeError:
        # Older PyTorch versions do not support weights_only.
        checkpoint = torch.load(path, map_location=map_location)

    if not isinstance(checkpoint, Mapping):
        raise ValueError(
            "Unsupported checkpoint format: expected a mapping. "
            f"Got {type(checkpoint).__name__}."
        )

    return _split_checkpoint(checkpoint)


def load_model(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load the segmentation U-Net and its checkpoint metadata.

    The state dict is loaded with ``strict=True`` so an architecture mismatch
    fails loudly instead of silently producing incorrect predictions.
    """

    path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT_PATH

    try:
        state_dict, metadata = load_checkpoint(
            checkpoint_path=path,
            map_location=device,
        )
    except TypeError:
        # Older PyTorch versions do not accept weights_only.
        checkpoint = torch.load(path, map_location=device)
        if not isinstance(checkpoint, Mapping):
            raise ValueError(
                "Unsupported checkpoint format: expected a mapping. "
                f"Got {type(checkpoint).__name__}."
            )
        state_dict, metadata = _split_checkpoint(checkpoint)

    model = build_model(
        encoder_name=str(metadata.get("encoder_name", ENCODER_NAME)),
        input_channels=int(metadata.get("input_channels", INPUT_CHANNELS)),
        classes=int(metadata.get("classes", NUM_CLASSES)),
    )

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    return model, metadata
