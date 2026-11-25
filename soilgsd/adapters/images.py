"""Photo loading at a common physical scale.

:class:`PhotoScaler` rotates every photo by its EXIF tag, keeps its first frame (some iPhone files are MPO), crops
the centre (the tray frame and the lamp sit at the edges) and resamples it with area averaging to
``ScaleSpec.target_ppm`` pixels per millimetre. Training photos are already at about 4.55-4.60 px/mm, so the default
4.5 leaves them nearly untouched and brings the native-resolution test photos (14-20 px/mm) to the training scale.

Photos stored above the target scale can also be re-encoded as JPEG (``degrade_quality``), mimicking the host's
downsample-and-save of the training photos. Results are cached as PNG under ``<cache>/scaled/<spec tag>/``.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

from soilgsd.domain.errors import ConfigurationError, DataError
from soilgsd.domain.samples import Photo

CACHE_ROOT = Path(os.environ.get("SOILGSD_CACHE", "data/cache"))
"""Root of every derived cache; ``SOILGSD_CACHE`` moves it."""

RgbArray = NDArray[np.uint8]
"""(height, width, 3) RGB image."""


@dataclass(frozen=True)
class ScaleSpec:
    """How a photo is brought to the common scale.

    Attributes:
        target_ppm: output pixels per millimetre.
        crop: kept fraction of each side, centred (0.6 keeps the middle 60% x 60%).
        degrade_quality: JPEG quality applied after downsampling photos that were above the target scale; 0 disables.

    Raises:
        ConfigurationError: a value out of range.
    """

    target_ppm: float = 4.5
    crop: float = 0.6
    degrade_quality: int = 0

    def __post_init__(self) -> None:
        if not self.target_ppm > 0:
            raise ConfigurationError(f"target_ppm must be positive, got {self.target_ppm}")
        if not 0 < self.crop <= 1:
            raise ConfigurationError(f"crop must be in (0, 1], got {self.crop}")
        if not 0 <= self.degrade_quality <= 95:
            raise ConfigurationError(f"degrade_quality must be in [0, 95], got {self.degrade_quality}")

    @property
    def tag(self) -> str:
        """Cache-directory name, unique per setting."""
        return f"ppm{self.target_ppm:g}_crop{self.crop:g}_q{self.degrade_quality}"


def open_photo(path: str | Path) -> Image.Image:
    """First frame of a photo, EXIF-rotated, as RGB.

    Raises:
        DataError: the file is missing or not a readable image.
    """
    try:
        with Image.open(path) as image:
            image.seek(0)
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise DataError(f"cannot read photo {path}: {exc}") from exc


def atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Write ``payload`` to ``target`` through a temporary file and a rename, so readers never see a partial file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class PhotoScaler:
    """Loads photos at the common scale of ``spec``, caching the result.

    Attributes:
        spec: scale, crop and degradation.
        cache_root: cache root; ``None`` uses :data:`CACHE_ROOT` at call time.
    """

    spec: ScaleSpec = field(default_factory=ScaleSpec)
    cache_root: Path | None = None

    def cache_path(self, photo: Photo) -> Path:
        """Where the scaled copy of ``photo`` is cached (keyed by its path)."""
        root = CACHE_ROOT if self.cache_root is None else self.cache_root
        key = hashlib.sha1(photo.path.encode()).hexdigest()[:16]
        return root / "scaled" / self.spec.tag / f"{key}.png"

    def load(self, photo: Photo) -> RgbArray:
        """RGB array of the photo's centre at ``spec.target_ppm`` pixels per millimetre.

        Raises:
            DataError: the photo cannot be read. A corrupt cached copy is deleted and rebuilt.
        """
        target = self.cache_path(photo)
        if target.exists():
            try:
                with Image.open(target) as cached:
                    return np.asarray(cached.convert("RGB"))
            except (UnidentifiedImageError, OSError):
                target.unlink(missing_ok=True)
        image = self.scale(photo)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        atomic_write_bytes(target, buffer.getvalue())
        return np.asarray(image)

    def scale(self, photo: Photo) -> Image.Image:
        """Crop, resample and optionally degrade one photo (no cache)."""
        image = open_photo(photo.path)
        width, height = image.size
        ppm = photo.camera.effective_ppm(width, height)
        keep_w, keep_h = round(width * self.spec.crop), round(height * self.spec.crop)
        left, top = (width - keep_w) // 2, (height - keep_h) // 2
        image = image.crop((left, top, left + keep_w, top + keep_h))
        factor = self.spec.target_ppm / ppm
        size = (max(1, round(keep_w * factor)), max(1, round(keep_h * factor)))
        image = image.resize(size, Image.Resampling.BOX if factor < 1 else Image.Resampling.BICUBIC)
        if self.spec.degrade_quality and factor < 0.9:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=self.spec.degrade_quality)
            with Image.open(io.BytesIO(buffer.getvalue())) as degraded:
                image = degraded.convert("RGB")
        return image
