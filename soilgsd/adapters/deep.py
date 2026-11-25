"""Frozen pretrained-backbone embeddings of photo tiles at the common physical scale.

Each photo is brought to the common pixels per millimetre (:class:`~soilgsd.adapters.images.PhotoScaler`), converted
to standardised grey (colour transfers badly between phones) and replicated to three channels, then cut into square
tiles (224 px = about 50 mm at 4.5 px/mm). The backbone's pooled embedding is averaged over the tiles.

Default backbone: DINOv2 ViT-S/14 (``timm/vit_small_patch14_dinov2.lvd142m``, Apache-2.0, 22 M parameters, 384-d).
``torch`` and ``timm`` are imported lazily, so the rest of the package works without them; the model is loaded once
per process and runs on Apple MPS when available, else on CPU.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from soilgsd.adapters.images import PhotoScaler
from soilgsd.adapters.texture import standardised_grey
from soilgsd.application.ports import FloatArray
from soilgsd.domain.errors import ConfigurationError
from soilgsd.domain.samples import Photo

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@functools.cache
def _backbone(model_name: str, img_size: int) -> tuple[Any, Any]:
    """Load ``model_name`` from timm once per process at input size ``img_size`` (position embeddings resampled);
    returns (model in eval mode, torch device).

    Raises:
        ConfigurationError: torch/timm missing or the model cannot be created.
    """
    try:
        import timm
        import torch
    except ImportError as exc:
        raise ConfigurationError("deep features need torch and timm (requirements-dev.txt)") from exc
    try:
        model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=img_size)
    except Exception as exc:  # timm raises several unrelated types (RuntimeError, OSError, HF hub errors)
        raise ConfigurationError(f"cannot load backbone {model_name!r}: {exc}") from exc
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return model.eval().to(device), device


def tile_origins(height: int, width: int, tile: int, stride: int, max_tiles: int) -> list[tuple[int, int]]:
    """Top-left corners of a regular tile grid covering the image, thinned evenly to at most ``max_tiles``.

    An image smaller than a tile yields one tile at (0, 0); the caller pads it.
    """
    rows = list(range(0, max(1, height - tile + 1), stride)) or [0]
    cols = list(range(0, max(1, width - tile + 1), stride)) or [0]
    origins = list(itertools.product(rows, cols))
    if len(origins) > max_tiles:
        keep = np.linspace(0, len(origins) - 1, max_tiles).round().astype(int)
        origins = [origins[i] for i in keep]
    return origins


@dataclass(frozen=True)
class DeepFeatures:
    """:class:`~soilgsd.application.ports.FeatureExtractor` of tile-averaged frozen backbone embeddings.

    Attributes:
        scaler: common scale, crop and cache of the input photos.
        model_name: timm model id with pretrained weights.
        tile_px: tile side in pixels at the common scale (the backbone's input size).
        stride_px: step between tiles.
        max_tiles: cap on tiles per photo (evenly thinned).
        batch: tiles per forward pass.
        max_workers: worker processes the feature cache may use (1: one model in memory, on the GPU).

    Raises:
        ConfigurationError: non-positive sizes.
    """

    scaler: PhotoScaler = field(default_factory=PhotoScaler)
    model_name: str = "vit_small_patch14_dinov2.lvd142m"
    tile_px: int = 224
    stride_px: int = 160
    max_tiles: int = 24
    batch: int = 8
    max_workers: int = 1

    def __post_init__(self) -> None:
        if min(self.tile_px, self.stride_px, self.max_tiles, self.batch) < 1:
            raise ConfigurationError("tile_px, stride_px, max_tiles and batch must be positive")

    @property
    def name(self) -> str:
        """Cache key covering every parameter that changes the output."""
        return f"deep_{self.model_name}_{self.scaler.spec.tag}_t{self.tile_px}_s{self.stride_px}_m{self.max_tiles}_grey"

    def tiles(self, photo: Photo) -> np.ndarray:
        """(n_tiles, 3, tile, tile) float32 network input: standardised grey, ImageNet-normalised."""
        grey = standardised_grey(self.scaler.load(photo))
        unit = np.clip(0.5 + grey * 0.2, 0.0, 1.0)  # +-2.5 sd -> [0, 1]
        h, w = unit.shape
        if h < self.tile_px or w < self.tile_px:
            unit = np.pad(unit, ((0, max(0, self.tile_px - h)), (0, max(0, self.tile_px - w))), mode="reflect")
            h, w = unit.shape
        out = []
        for top, left in tile_origins(h, w, self.tile_px, self.stride_px, self.max_tiles):
            patch = unit[top : top + self.tile_px, left : left + self.tile_px]
            rgb = (np.repeat(patch[..., None], 3, axis=2) - IMAGENET_MEAN) / IMAGENET_STD
            out.append(rgb.transpose(2, 0, 1))
        return np.stack(out).astype(np.float32)

    def extract(self, photo: Photo) -> FloatArray:
        """Mean pooled embedding over the photo's tiles."""
        import torch

        model, device = _backbone(self.model_name, self.tile_px)
        tiles = self.tiles(photo)
        embeddings = []
        with torch.inference_mode():
            for start in range(0, len(tiles), self.batch):
                chunk = torch.from_numpy(tiles[start : start + self.batch]).to(device)
                embeddings.append(model(chunk).float().cpu().numpy())
        return np.concatenate(embeddings).mean(axis=0).astype(np.float64)
